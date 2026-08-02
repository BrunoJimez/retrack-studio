"""The reference library: what a track gets compared against.

RETRACK cannot compare your track to "all recorded music" — no offline program
can, and any that claims to is querying someone's paid API. What it can do,
and what is actually useful, is compare against a corpus *you* assemble: your
own back catalogue, your sample packs, the reference tracks in your genre, the
stems you licensed.

That framing matters for the originality report. The result is always "how
much of this track is accounted for by material in your reference library",
never "how original is this in absolute terms", and the report says so.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retrack.audio.io import SUPPORTED_EXTENSIONS, audio_fingerprint_key, load_audio
from retrack.authorship.fingerprint import Fingerprint, build_fingerprint
from retrack.logging_setup import get_logger

log = get_logger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id            INTEGER PRIMARY KEY,
    content_key   TEXT UNIQUE NOT NULL,
    path          TEXT NOT NULL,
    title         TEXT,
    artist        TEXT,
    duration      REAL,
    bpm           REAL,
    key_name      TEXT,
    added_at      TEXT DEFAULT (datetime('now')),
    fingerprint   BLOB,
    chromaprint   TEXT,
    embedding     BLOB,
    metadata      TEXT
);
CREATE INDEX IF NOT EXISTS idx_tracks_key ON tracks(content_key);
CREATE INDEX IF NOT EXISTS idx_tracks_bpm ON tracks(bpm);

-- Inverted index: hash -> track. This is what makes lookup fast enough to be
-- usable on a library of thousands rather than requiring a full scan.
CREATE TABLE IF NOT EXISTS hashes (
    hash      INTEGER NOT NULL,
    track_id  INTEGER NOT NULL,
    offset    INTEGER NOT NULL,
    FOREIGN KEY(track_id) REFERENCES tracks(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_hashes_hash ON hashes(hash);
CREATE INDEX IF NOT EXISTS idx_hashes_track ON hashes(track_id);
"""


@dataclass(slots=True)
class ReferenceTrack:
    id: int
    content_key: str
    path: str
    title: str
    artist: str
    duration: float
    bpm: float
    key_name: str

    @property
    def display_name(self) -> str:
        if self.artist and self.title:
            return f"{self.artist} — {self.title}"
        return self.title or Path(self.path).stem


class ReferenceDatabase:
    """SQLite-backed fingerprint and metadata store."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(self.path))
        self._connection.executescript(_SCHEMA)
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> ReferenceDatabase:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- writing ------------------------------------------------------------
    def add_track(
        self,
        path: str | Path,
        *,
        fingerprint: Fingerprint | None = None,
        title: str = "",
        artist: str = "",
        bpm: float = 0.0,
        key_name: str = "",
        embedding: np.ndarray | None = None,
        metadata: dict | None = None,
        replace: bool = False,
    ) -> int | None:
        """Index one audio file. Returns its row id, or ``None`` if skipped."""
        path = Path(path).expanduser().resolve()
        if not path.exists():
            log.warning("reference file missing: %s", path)
            return None

        content_key = audio_fingerprint_key(path)
        existing = self._connection.execute(
            "SELECT id FROM tracks WHERE content_key = ?", (content_key,)
        ).fetchone()
        if existing and not replace:
            log.debug("already indexed: %s", path.name)
            return int(existing[0])
        if existing:
            self.remove_track(int(existing[0]))

        if fingerprint is None:
            buffer = load_audio(path, sr=11025, mono=True, max_duration=900)
            fingerprint = build_fingerprint(
                buffer.mono(), buffer.sr, source=str(path), with_chromaprint=path
            )
            title = title or buffer.metadata.get("title", "") or path.stem
            artist = artist or buffer.metadata.get("artist", "")
            duration = buffer.duration
        else:
            duration = fingerprint.duration

        cursor = self._connection.execute(
            """
            INSERT INTO tracks
                (content_key, path, title, artist, duration, bpm, key_name,
                 fingerprint, chromaprint, embedding, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                content_key, str(path), title or path.stem, artist, duration, bpm, key_name,
                fingerprint.to_bytes(), fingerprint.chromaprint,
                embedding.astype(np.float32).tobytes() if embedding is not None else None,
                json.dumps(metadata or {}),
            ),
        )
        track_id = int(cursor.lastrowid)

        # Cap how many offsets per hash go into the index. A few hashes recur
        # hundreds of times (a sustained pad, a repeated loop) and indexing
        # every occurrence bloats the table without improving matching.
        rows = [
            (int(key & 0x7FFFFFFFFFFFFFFF), track_id, int(offset))
            for key, offsets in fingerprint.hashes.items()
            for offset in offsets[:8]
        ]
        self._connection.executemany(
            "INSERT INTO hashes (hash, track_id, offset) VALUES (?, ?, ?)", rows
        )
        self._connection.commit()

        log.info("indexed '%s' (%d hashes)", title or path.name, len(rows))
        return track_id

    def add_folder(
        self, folder: str | Path, *, recursive: bool = True, progress=None
    ) -> list[int]:
        """Index every audio file under *folder*."""
        folder = Path(folder).expanduser()
        pattern = "**/*" if recursive else "*"
        files = [
            p for p in sorted(folder.glob(pattern))
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        added: list[int] = []
        for index, file in enumerate(files):
            if progress:
                progress(file.name, (index + 1) / max(len(files), 1))
            try:
                track_id = self.add_track(file)
                if track_id is not None:
                    added.append(track_id)
            except Exception as exc:
                log.warning("could not index %s: %s", file.name, exc)
        log.info("indexed %d of %d files from %s", len(added), len(files), folder)
        return added

    def remove_track(self, track_id: int) -> None:
        self._connection.execute("DELETE FROM hashes WHERE track_id = ?", (track_id,))
        self._connection.execute("DELETE FROM tracks WHERE id = ?", (track_id,))
        self._connection.commit()

    # -- reading ------------------------------------------------------------
    def track_count(self) -> int:
        return int(
            self._connection.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
        )

    def hash_count(self) -> int:
        return int(
            self._connection.execute("SELECT COUNT(*) FROM hashes").fetchone()[0]
        )

    def get_track(self, track_id: int) -> ReferenceTrack | None:
        row = self._connection.execute(
            "SELECT id, content_key, path, title, artist, duration, bpm, key_name "
            "FROM tracks WHERE id = ?",
            (track_id,),
        ).fetchone()
        return ReferenceTrack(*row) if row else None

    def all_tracks(self) -> list[ReferenceTrack]:
        rows = self._connection.execute(
            "SELECT id, content_key, path, title, artist, duration, bpm, key_name "
            "FROM tracks ORDER BY artist, title"
        ).fetchall()
        return [ReferenceTrack(*row) for row in rows]

    def get_fingerprint(self, track_id: int) -> Fingerprint | None:
        row = self._connection.execute(
            "SELECT fingerprint, duration FROM tracks WHERE id = ?", (track_id,)
        ).fetchone()
        if not row or row[0] is None:
            return None
        fingerprint = Fingerprint.from_bytes(row[0])
        fingerprint.duration = row[1] or fingerprint.duration
        return fingerprint

    def get_embedding(self, track_id: int) -> np.ndarray | None:
        row = self._connection.execute(
            "SELECT embedding FROM tracks WHERE id = ?", (track_id,)
        ).fetchone()
        if not row or row[0] is None:
            return None
        return np.frombuffer(row[0], dtype=np.float32)

    # -- searching ----------------------------------------------------------
    def candidates_for(
        self, fingerprint: Fingerprint, *, limit: int = 20, min_hits: int = 8
    ) -> list[tuple[int, int]]:
        """Fast pre-filter: tracks sharing the most hashes. ``[(track_id, hits)]``.

        This is the step that keeps the whole thing tractable. Comparing a
        query against every reference in full costs O(library); an inverted
        index turns it into a single indexed lookup and reduces the expensive
        alignment step to a handful of plausible candidates.
        """
        if not fingerprint.hashes:
            return []

        keys = [int(k & 0x7FFFFFFFFFFFFFFF) for k in fingerprint.hashes]
        counts: dict[int, int] = {}

        # SQLite has a parameter limit, so query in chunks.
        chunk = 900
        for start in range(0, len(keys), chunk):
            batch = keys[start : start + chunk]
            placeholders = ",".join("?" * len(batch))
            rows = self._connection.execute(
                f"SELECT track_id, COUNT(*) FROM hashes WHERE hash IN ({placeholders}) "
                "GROUP BY track_id",
                batch,
            ).fetchall()
            for track_id, count in rows:
                counts[int(track_id)] = counts.get(int(track_id), 0) + int(count)

        ranked = sorted(counts.items(), key=lambda item: -item[1])
        return [(t, c) for t, c in ranked if c >= min_hits][:limit]

    def stats(self) -> dict:
        return {
            "path": str(self.path),
            "tracks": self.track_count(),
            "hashes": self.hash_count(),
            "size_mb": round(self.path.stat().st_size / (1024 * 1024), 2)
            if self.path.exists()
            else 0.0,
        }
