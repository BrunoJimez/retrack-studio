"""Plugin scanning and the plugin registry.

Scanning runs each candidate in a **subprocess**. That is not paranoia: a
badly written VST will segfault, hang, or pop up a modal dialog on load, and
any of those inside the host process takes the whole program down. A crashed
subprocess costs one plugin and a blacklist entry.

Results are cached in SQLite so a rescan only touches plugins whose file has
changed.
"""

from __future__ import annotations

import json
import platform
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from retrack.logging_setup import get_logger

log = get_logger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS plugins (
    id           INTEGER PRIMARY KEY,
    path         TEXT UNIQUE NOT NULL,
    name         TEXT,
    vendor       TEXT,
    format       TEXT,
    is_instrument INTEGER DEFAULT 0,
    parameters   INTEGER DEFAULT 0,
    mtime        REAL,
    size         INTEGER,
    scanned_at   REAL,
    status       TEXT DEFAULT 'ok',
    error        TEXT,
    metadata     TEXT
);
CREATE INDEX IF NOT EXISTS idx_plugins_name ON plugins(name);
CREATE INDEX IF NOT EXISTS idx_plugins_status ON plugins(status);
"""


def default_scan_paths() -> list[Path]:
    """Where plugins normally live on this platform."""
    system = platform.system()
    paths: list[Path] = []

    if system == "Windows":
        program_files = Path("C:/Program Files")
        paths += [
            program_files / "Common Files/VST3",
            program_files / "Common Files/CLAP",
            program_files / "VSTPlugins",
            program_files / "Steinberg/VSTPlugins",
            Path("C:/Program Files (x86)/Common Files/VST3"),
            Path.home() / "AppData/Local/Programs/Common/VST3",
            Path.home() / "AppData/Local/Programs/Common/CLAP",
        ]
    elif system == "Darwin":
        paths += [
            Path("/Library/Audio/Plug-Ins/VST3"),
            Path("/Library/Audio/Plug-Ins/Components"),
            Path("/Library/Audio/Plug-Ins/CLAP"),
            Path.home() / "Library/Audio/Plug-Ins/VST3",
            Path.home() / "Library/Audio/Plug-Ins/Components",
            Path.home() / "Library/Audio/Plug-Ins/CLAP",
        ]
    else:
        paths += [
            Path("/usr/lib/vst3"), Path("/usr/local/lib/vst3"),
            Path("/usr/lib/clap"), Path("/usr/local/lib/clap"),
            Path.home() / ".vst3", Path.home() / ".clap",
        ]

    return [p for p in paths if p.exists()]


#: Extensions that hold a plugin. On Windows and Linux VST3 is a directory.
PLUGIN_SUFFIXES = {".vst3", ".clap", ".component", ".dll", ".so", ".vst"}


@dataclass(slots=True)
class ScannedPlugin:
    path: str
    name: str
    vendor: str = ""
    format: str = ""
    is_instrument: bool = False
    parameters: int = 0
    status: str = "ok"  # ok | failed | blacklisted | timeout
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "path": self.path, "name": self.name, "vendor": self.vendor,
            "format": self.format, "is_instrument": self.is_instrument,
            "parameters": self.parameters, "status": self.status, "error": self.error,
        }


# ---------------------------------------------------------------------------
# Subprocess probe
# ---------------------------------------------------------------------------

#: Runs in a fresh interpreter so a crashing plugin cannot take RETRACK with it.
_PROBE_SOURCE = r"""
import json, sys
path = sys.argv[1]
try:
    from pedalboard import load_plugin
    try:
        plugin = load_plugin(path)
    except Exception as exc:
        # Some containers hold several plugins; the error names them.
        message = str(exc)
        import re
        names = re.findall(r'"([^"]+)"', message)
        if not names:
            raise
        plugin = load_plugin(path, plugin_name=names[0])
    info = {
        "ok": True,
        "name": getattr(plugin, "name", ""),
        "is_instrument": bool(getattr(plugin, "is_instrument", False)),
        "parameters": len(getattr(plugin, "parameters", {}) or {}),
    }
except Exception as exc:
    info = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400]}
print(json.dumps(info))
"""


def probe_plugin(path: Path, timeout: float = 20.0) -> ScannedPlugin:
    """Load one plugin in a subprocess and report what it is."""
    plugin_format = (
        "vst3" if path.suffix.lower() == ".vst3" else
        "clap" if path.suffix.lower() == ".clap" else
        "au" if path.suffix.lower() == ".component" else
        "vst2" if path.suffix.lower() in (".dll", ".so", ".vst") else "unknown"
    )
    result = ScannedPlugin(path=str(path), name=path.stem, format=plugin_format)

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE_SOURCE, str(path)],
            capture_output=True, text=True, timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        result.status = "timeout"
        result.error = f"did not respond within {timeout:.0f}s"
        return result
    except Exception as exc:
        result.status = "failed"
        result.error = str(exc)[:300]
        return result

    if proc.returncode != 0 and not proc.stdout.strip():
        result.status = "failed"
        result.error = (proc.stderr or "crashed during load").strip()[:300]
        return result

    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        result.status = "failed"
        result.error = "unreadable probe output"
        return result

    if not data.get("ok"):
        result.status = "failed"
        result.error = str(data.get("error", ""))[:300]
        return result

    result.name = data.get("name") or path.stem
    result.is_instrument = bool(data.get("is_instrument"))
    result.parameters = int(data.get("parameters", 0))
    return result


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class PluginRegistry:
    """SQLite-backed cache of scanned plugins."""

    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            from retrack.config import get_settings

            path = get_settings().paths.plugin_db
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(self.path))
        self._connection.executescript(_SCHEMA)
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> PluginRegistry:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- scanning -----------------------------------------------------------
    def find_candidates(self, directories: list[Path] | None = None) -> list[Path]:
        directories = directories or default_scan_paths()
        found: list[Path] = []
        for directory in directories:
            directory = Path(directory)
            if not directory.exists():
                continue
            try:
                for entry in directory.rglob("*"):
                    if entry.suffix.lower() in PLUGIN_SUFFIXES:
                        found.append(entry)
                        # A .vst3 bundle is a directory; do not descend into it.
                        if entry.is_dir():
                            continue
            except OSError as exc:
                log.debug("cannot scan %s: %s", directory, exc)
        return sorted(set(found))

    def scan(
        self,
        directories: list[Path] | None = None,
        *,
        blacklist: list[str] | None = None,
        timeout: float = 20.0,
        force: bool = False,
        progress: Callable[[str, float], None] | None = None,
    ) -> list[ScannedPlugin]:
        """Scan for plugins, skipping unchanged ones unless *force*."""
        from retrack.system import deps

        if not deps.has("pedalboard"):
            log.warning(
                'plugin scanning needs pedalboard. Install with: pip install -e ".[plugins]"'
            )
            return []

        blacklist = [b.lower() for b in (blacklist or [])]
        candidates = self.find_candidates(directories)
        log.info("scanning %d plugin candidates", len(candidates))

        results: list[ScannedPlugin] = []
        for index, path in enumerate(candidates):
            if progress:
                progress(path.name, (index + 1) / max(len(candidates), 1))

            if any(b in str(path).lower() for b in blacklist):
                results.append(
                    ScannedPlugin(str(path), path.stem, status="blacklisted",
                                  error="excluded by the blacklist")
                )
                continue

            try:
                stat = path.stat()
            except OSError:
                continue

            if not force:
                row = self._connection.execute(
                    "SELECT name, vendor, format, is_instrument, parameters, status, error, "
                    "mtime, size FROM plugins WHERE path = ?",
                    (str(path),),
                ).fetchone()
                if row and abs((row[7] or 0) - stat.st_mtime) < 1 and row[8] == stat.st_size:
                    results.append(
                        ScannedPlugin(str(path), row[0] or path.stem, row[1] or "",
                                      row[2] or "", bool(row[3]), int(row[4] or 0),
                                      row[5] or "ok", row[6] or "")
                    )
                    continue

            result = probe_plugin(path, timeout=timeout)
            self._store(result, stat.st_mtime, stat.st_size)
            results.append(result)

        ok = sum(1 for r in results if r.status == "ok")
        log.info(
            "plugin scan complete: %d usable, %d failed, %d skipped",
            ok, sum(1 for r in results if r.status == "failed"),
            len(results) - ok - sum(1 for r in results if r.status == "failed"),
        )
        return results

    def _store(self, plugin: ScannedPlugin, mtime: float, size: int) -> None:
        self._connection.execute(
            """
            INSERT INTO plugins
              (path, name, vendor, format, is_instrument, parameters, mtime, size,
               scanned_at, status, error, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
              name=excluded.name, vendor=excluded.vendor, format=excluded.format,
              is_instrument=excluded.is_instrument, parameters=excluded.parameters,
              mtime=excluded.mtime, size=excluded.size, scanned_at=excluded.scanned_at,
              status=excluded.status, error=excluded.error
            """,
            (
                plugin.path, plugin.name, plugin.vendor, plugin.format,
                int(plugin.is_instrument), plugin.parameters, mtime, size,
                time.time(), plugin.status, plugin.error, "{}",
            ),
        )
        self._connection.commit()

    # -- queries ------------------------------------------------------------
    def all_plugins(self, *, status: str = "ok") -> list[ScannedPlugin]:
        rows = self._connection.execute(
            "SELECT path, name, vendor, format, is_instrument, parameters, status, error "
            "FROM plugins WHERE status = ? ORDER BY name COLLATE NOCASE",
            (status,),
        ).fetchall()
        return [
            ScannedPlugin(r[0], r[1] or "", r[2] or "", r[3] or "", bool(r[4]),
                          int(r[5] or 0), r[6] or "", r[7] or "")
            for r in rows
        ]

    def instruments(self) -> list[ScannedPlugin]:
        return [p for p in self.all_plugins() if p.is_instrument]

    def effects(self) -> list[ScannedPlugin]:
        return [p for p in self.all_plugins() if not p.is_instrument]

    def search(self, query: str) -> list[ScannedPlugin]:
        pattern = f"%{query}%"
        rows = self._connection.execute(
            "SELECT path, name, vendor, format, is_instrument, parameters, status, error "
            "FROM plugins WHERE status='ok' AND (name LIKE ? OR path LIKE ?) "
            "ORDER BY name COLLATE NOCASE LIMIT 200",
            (pattern, pattern),
        ).fetchall()
        return [
            ScannedPlugin(r[0], r[1] or "", r[2] or "", r[3] or "", bool(r[4]),
                          int(r[5] or 0), r[6] or "", r[7] or "")
            for r in rows
        ]

    def stats(self) -> dict:
        counts = dict(
            self._connection.execute(
                "SELECT status, COUNT(*) FROM plugins GROUP BY status"
            ).fetchall()
        )
        return {
            "database": str(self.path),
            "total": sum(counts.values()),
            "by_status": counts,
            "instruments": len(self.instruments()),
            "effects": len(self.effects()),
        }

    def clear(self) -> None:
        self._connection.execute("DELETE FROM plugins")
        self._connection.commit()
