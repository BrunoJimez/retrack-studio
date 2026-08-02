"""VST3 / CLAP / AU plugin hosting, plus RETRACK's native Python plugin API.

Two very different things live here under one word:

**External plugins** — your VST3s, hosted through Spotify's ``pedalboard``.
This is optional and GPL-licensed; see NOTICE.md before redistributing.

**Native plugins** — small Python classes implementing
:class:`RetrackPlugin`, dropped into the plugins folder. These can do things a
VST cannot: add an analysis stage, add an exporter, add a rule to the AI
advisor. That is the extension point that makes RETRACK worth building on.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from abc import ABC
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from retrack.logging_setup import get_logger
from retrack.system import deps

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# External plugins (VST3 / CLAP / AU)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PluginParameter:
    name: str
    value: float
    min_value: float = 0.0
    max_value: float = 1.0
    units: str = ""
    #: Discrete choices for a menu parameter.
    choices: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name, "value": self.value,
            "range": [self.min_value, self.max_value],
            "units": self.units, "choices": list(self.choices),
        }


@dataclass(slots=True)
class LoadedPlugin:
    """A live plugin instance."""

    uid: str
    name: str
    path: str
    format: str  # vst3 | clap | au
    is_instrument: bool
    parameters: dict[str, PluginParameter] = field(default_factory=dict)
    _instance: Any = field(default=None, repr=False)
    bypass: bool = False

    def set_parameter(self, name: str, value: float) -> bool:
        if self._instance is None:
            return False
        try:
            setattr(self._instance, name, value)
            if name in self.parameters:
                self.parameters[name].value = value
            return True
        except Exception as exc:
            log.warning("could not set %s.%s: %s", self.name, name, exc)
            return False

    def process(self, audio: np.ndarray, sr: int, *, reset: bool = False) -> np.ndarray:
        """Process ``(channels, frames)`` audio through the plugin."""
        if self._instance is None or self.bypass:
            return audio
        try:
            # pedalboard works in (frames, channels).
            processed = self._instance(audio.T, sr, reset=reset)
            return np.ascontiguousarray(processed.T.astype(np.float32))
        except Exception as exc:
            log.warning("plugin '%s' failed while processing: %s", self.name, exc)
            return audio

    def show_editor(self) -> bool:
        """Open the plugin's own window. Blocks until it is closed."""
        if self._instance is None:
            return False
        try:
            self._instance.show_editor()
            return True
        except Exception as exc:
            log.warning("could not open the editor for '%s': %s", self.name, exc)
            return False

    def snapshot(self) -> dict[str, float]:
        """Current parameter values, for saving with a project."""
        return {name: parameter.value for name, parameter in self.parameters.items()}

    def restore(self, values: dict[str, float]) -> int:
        applied = 0
        for name, value in values.items():
            if self.set_parameter(name, value):
                applied += 1
        return applied

    def to_dict(self) -> dict:
        return {
            "uid": self.uid, "name": self.name, "path": self.path,
            "format": self.format, "is_instrument": self.is_instrument,
            "bypass": self.bypass,
            "parameters": {k: v.to_dict() for k, v in self.parameters.items()},
        }


class PluginHost:
    """Loads and runs external plugins."""

    def __init__(self) -> None:
        self._loaded: dict[str, LoadedPlugin] = {}

    @property
    def available(self) -> bool:
        return deps.has("pedalboard")

    def unavailable_reason(self) -> str:
        if self.available:
            return ""
        return (
            "Plugin hosting needs `pedalboard`.\n"
            '  Install with: pip install -e ".[plugins]"\n'
            "  Note: pedalboard is GPL-3.0. Using it privately is unrestricted, but "
            "redistributing a bundle that includes it makes the bundle GPL — see "
            "NOTICE.md."
        )

    def load(self, path: str | Path, *, plugin_name: str | None = None) -> LoadedPlugin | None:
        """Instantiate a plugin from a file path."""
        if not self.available:
            log.warning(self.unavailable_reason())
            return None

        path = Path(path)
        try:
            from pedalboard import load_plugin

            instance = (
                load_plugin(str(path), plugin_name=plugin_name)
                if plugin_name
                else load_plugin(str(path))
            )
        except Exception as exc:
            log.error("could not load plugin %s: %s", path.name, exc)
            return None

        suffix = path.suffix.lower()
        plugin_format = (
            "vst3" if suffix == ".vst3" else
            "clap" if suffix == ".clap" else
            "au" if suffix == ".component" else "unknown"
        )
        name = getattr(instance, "name", path.stem)
        uid = f"{plugin_format}:{name}:{abs(hash(str(path))) % 10**8}"

        plugin = LoadedPlugin(
            uid=uid,
            name=name,
            path=str(path),
            format=plugin_format,
            is_instrument=bool(getattr(instance, "is_instrument", False)),
            _instance=instance,
        )
        plugin.parameters = self._read_parameters(instance)
        self._loaded[uid] = plugin
        log.info(
            "loaded %s '%s' (%s) with %d parameters",
            plugin_format, name, "instrument" if plugin.is_instrument else "effect",
            len(plugin.parameters),
        )
        return plugin

    @staticmethod
    def _read_parameters(instance) -> dict[str, PluginParameter]:
        parameters: dict[str, PluginParameter] = {}
        try:
            raw = getattr(instance, "parameters", {}) or {}
            for name, parameter in raw.items():
                try:
                    value = float(getattr(parameter, "raw_value", 0.0))
                except (TypeError, ValueError):
                    value = 0.0
                choices = []
                try:
                    choices = [str(v) for v in (getattr(parameter, "valid_values", None) or [])]
                except Exception:
                    pass
                parameters[str(name)] = PluginParameter(
                    name=str(name),
                    value=value,
                    min_value=float(getattr(parameter, "min_value", 0.0) or 0.0),
                    max_value=float(getattr(parameter, "max_value", 1.0) or 1.0),
                    units=str(getattr(parameter, "units", "") or ""),
                    choices=choices[:64],
                )
        except Exception as exc:
            log.debug("could not read plugin parameters: %s", exc)
        return parameters

    def unload(self, uid: str) -> None:
        self._loaded.pop(uid, None)

    def get(self, uid: str) -> LoadedPlugin | None:
        return self._loaded.get(uid)

    @property
    def loaded(self) -> list[LoadedPlugin]:
        return list(self._loaded.values())

    def process_chain(
        self, audio: np.ndarray, sr: int, uids: list[str], *, reset: bool = False
    ) -> np.ndarray:
        """Run audio through several plugins in order."""
        out = audio
        for uid in uids:
            plugin = self._loaded.get(uid)
            if plugin is not None:
                out = plugin.process(out, sr, reset=reset)
        return out


# ---------------------------------------------------------------------------
# Native Python plugins
# ---------------------------------------------------------------------------


class RetrackPlugin(ABC):
    """Base class for a native RETRACK extension.

    Subclass it, drop the file in the plugins folder, and RETRACK loads it on
    start. Override only the hooks you need — every one is optional except the
    metadata.

    Example::

        class MyAnalyser(RetrackPlugin):
            name = "Kick tuner"
            version = "1.0"
            description = "Reports the fundamental of the kick drum."

            def on_analysis_complete(self, analysis):
                # add a finding, write a file, whatever you like
                return None
    """

    name: str = "unnamed plugin"
    version: str = "0.1"
    author: str = ""
    description: str = ""
    #: "analysis" | "effect" | "exporter" | "advisor" | "ui"
    category: str = "analysis"

    def setup(self, context: dict[str, Any]) -> None:
        """Called once when the plugin is loaded."""

    def teardown(self) -> None:
        """Called when RETRACK shuts down or the plugin is unloaded."""

    # -- hooks --------------------------------------------------------------
    def on_analysis_complete(self, analysis) -> None:
        """Inspect or augment a finished analysis."""

    def on_project_built(self, project, analysis) -> None:
        """Inspect or augment the reconstructed project."""

    def process_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Offline audio processing. Return the audio unchanged if not used."""
        return audio

    def provide_insights(self, analysis) -> list:
        """Return extra :class:`~retrack.ai.rules.Insight` objects."""
        return []

    def export(self, project, path: Path) -> Path | None:
        """Implement a custom export format."""
        return None

    def metadata(self) -> dict:
        return {
            "name": self.name, "version": self.version, "author": self.author,
            "description": self.description, "category": self.category,
            "class": type(self).__name__,
        }


class NativePluginLoader:
    """Discovers and loads :class:`RetrackPlugin` subclasses from a directory."""

    def __init__(self, directories: list[Path] | None = None) -> None:
        if directories is None:
            from retrack.config import get_settings

            directories = [get_settings().paths.data / "plugins"]
        self.directories = [Path(d) for d in directories]
        self.plugins: list[RetrackPlugin] = []
        self.errors: list[tuple[str, str]] = []

    def discover(self) -> list[Path]:
        found: list[Path] = []
        for directory in self.directories:
            if not directory.exists():
                continue
            for path in sorted(directory.glob("*.py")):
                if path.name.startswith("_"):
                    continue
                found.append(path)
            for path in sorted(directory.glob("*/__init__.py")):
                found.append(path.parent)
        return found

    def load_all(self, context: dict[str, Any] | None = None) -> list[RetrackPlugin]:
        """Load every discovered plugin. One failure never blocks the rest."""
        self.plugins.clear()
        self.errors.clear()
        context = context or {}

        for path in self.discover():
            try:
                self.plugins.extend(self._load_one(path, context))
            except Exception as exc:
                self.errors.append((str(path), str(exc)))
                log.warning("could not load plugin %s: %s", path.name, exc)

        if self.plugins:
            log.info(
                "loaded %d native plugin(s): %s",
                len(self.plugins), ", ".join(p.name for p in self.plugins),
            )
        return self.plugins

    def _load_one(self, path: Path, context: dict) -> list[RetrackPlugin]:
        module_name = f"retrack_plugin_{path.stem}"
        target = path / "__init__.py" if path.is_dir() else path

        spec = importlib.util.spec_from_file_location(module_name, target)
        if spec is None or spec.loader is None:
            raise ImportError(f"no import spec for {target}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        loaded: list[RetrackPlugin] = []
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, RetrackPlugin)
                and obj is not RetrackPlugin
                and obj.__module__ == module_name
            ):
                instance = obj()
                instance.setup(context)
                loaded.append(instance)
        return loaded

    def unload_all(self) -> None:
        for plugin in self.plugins:
            try:
                plugin.teardown()
            except Exception as exc:
                log.debug("teardown failed for %s: %s", plugin.name, exc)
        self.plugins.clear()

    def by_category(self, category: str) -> list[RetrackPlugin]:
        return [p for p in self.plugins if p.category == category]

    def status(self) -> dict:
        return {
            "directories": [str(d) for d in self.directories],
            "loaded": [p.metadata() for p in self.plugins],
            "errors": [{"path": p, "error": e} for p, e in self.errors],
        }
