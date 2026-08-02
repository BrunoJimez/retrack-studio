"""The live audio engine: decks, mixer, output stream, recording.

Owns the realtime callback. Everything inside it is bounded work on
pre-allocated buffers; anything expensive — loading a track, analysing it,
writing the recording to disk — happens on other threads and communicates
through simple, lock-free-enough state.

The engine is also usable with no sound card at all, rendering offline. That
is what makes a whole set reproducible in a test, and what lets you bounce a
recorded performance faster than realtime.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retrack.live.deck import Deck
from retrack.live.mixer import Mixer
from retrack.logging_setup import get_logger
from retrack.system import deps

log = get_logger(__name__)


@dataclass(slots=True)
class EngineStats:
    callbacks: int = 0
    underruns: int = 0
    #: Rolling mean of callback duration as a fraction of the block period.
    load: float = 0.0
    peak_load: float = 0.0
    latency_ms: float = 0.0
    running: bool = False
    device: str = ""

    def to_dict(self) -> dict:
        return {
            "callbacks": self.callbacks,
            "underruns": self.underruns,
            "load_pct": round(self.load * 100, 1),
            "peak_load_pct": round(self.peak_load * 100, 1),
            "latency_ms": round(self.latency_ms, 2),
            "running": self.running,
            "device": self.device,
        }


class LiveEngine:
    """Multi-deck DJ engine."""

    def __init__(
        self,
        *,
        deck_count: int = 4,
        sr: int = 44100,
        block_size: int = 512,
        channels: int = 2,
        settings=None,
    ) -> None:
        if settings is None:
            from retrack.config import get_settings

            settings = get_settings()
        self.settings = settings

        self.sr = sr
        self.block_size = block_size
        self.channels = channels

        self.decks = [Deck(i, sr, channels) for i in range(deck_count)]
        self.mixer = Mixer(deck_count, sr, channels)

        #: Which deck the sync clock follows. ``None`` = first playing deck.
        self.master_deck: int | None = None
        self.stats = EngineStats()

        self._stream = None
        self._lock = threading.RLock()
        self._recording = False
        self._record_chunks: list[np.ndarray] = []
        self._record_path: Path | None = None
        self._meter_callback: Callable[[dict], None] | None = None
        self._load_history: list[float] = []

        # Pre-allocated so the callback never allocates.
        self._blocks: dict[int, np.ndarray] = {
            i: np.zeros((channels, block_size), dtype=np.float32) for i in range(deck_count)
        }

    # -- device management --------------------------------------------------
    def available_devices(self) -> list[dict]:
        if not deps.has("sounddevice"):
            return []
        import sounddevice as sd

        apis = [api["name"] for api in sd.query_hostapis()]
        out = []
        for index, device in enumerate(sd.query_devices()):
            if device["max_output_channels"] < 2:
                continue
            out.append({
                "index": index,
                "name": device["name"],
                "api": apis[device["hostapi"]] if device["hostapi"] < len(apis) else "?",
                "channels": device["max_output_channels"],
                "default_sr": int(device["default_samplerate"]),
                "latency_ms": round(float(device["default_low_output_latency"]) * 1000, 2),
            })
        return out

    def start(self, device: int | str | None = None) -> bool:
        """Open the output stream. Returns ``False`` if audio is unavailable."""
        if not deps.has("sounddevice"):
            log.warning(
                'no realtime audio: sounddevice is not installed. Install with: '
                'pip install -e ".[live]"'
            )
            return False
        if self._stream is not None:
            return True

        import sounddevice as sd

        target = device if device is not None else self.settings.audio.output_device

        try:
            self._stream = sd.OutputStream(
                samplerate=self.sr,
                blocksize=self.block_size,
                channels=self.channels,
                dtype="float32",
                device=target,
                callback=self._callback,
                latency="low",
            )
            self._stream.start()
            self.stats.running = True
            self.stats.latency_ms = float(self._stream.latency) * 1000.0
            self.stats.device = str(self._stream.device)
            log.info(
                "audio engine started: %s, %d Hz, %d frames, %.1f ms latency",
                self.stats.device, self.sr, self.block_size, self.stats.latency_ms,
            )
            return True
        except Exception as exc:
            log.error("could not open the audio device: %s", exc)
            self._stream = None
            self.stats.running = False
            return False

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.stats.running = False

    # -- the callback -------------------------------------------------------
    def _callback(self, outdata, frames, time_info, status) -> None:
        started = time.perf_counter()
        if status:
            self.stats.underruns += 1

        try:
            master = self._render(frames)
            outdata[:] = master.T
        except Exception as exc:
            # Never propagate: an exception here stops the stream mid-set.
            log.error("audio callback error: %s", exc)
            outdata.fill(0.0)

        self.stats.callbacks += 1
        period = frames / self.sr
        load = (time.perf_counter() - started) / max(period, 1e-9)
        self._load_history.append(load)
        if len(self._load_history) > 64:
            self._load_history.pop(0)
        self.stats.load = float(np.mean(self._load_history))
        self.stats.peak_load = max(self.stats.peak_load, load)

    def _render(self, frames: int) -> np.ndarray:
        blocks: dict[int, np.ndarray] = {}
        for deck in self.decks:
            if deck.loaded and deck.playing:
                blocks[deck.id] = deck.render(frames)

        master, _cue = self.mixer.process(blocks, frames)

        if self._recording:
            self._record_chunks.append(master.copy())

        return master

    # -- offline rendering --------------------------------------------------
    def render_offline(self, seconds: float) -> np.ndarray:
        """Render without a sound card. Used by tests and set bouncing."""
        total = int(seconds * self.sr)
        out = np.zeros((self.channels, total), dtype=np.float32)
        cursor = 0
        while cursor < total:
            frames = min(self.block_size, total - cursor)
            out[:, cursor : cursor + frames] = self._render(frames)
            cursor += frames
        return out

    # -- sync ---------------------------------------------------------------
    def master(self) -> Deck | None:
        if self.master_deck is not None and 0 <= self.master_deck < len(self.decks):
            deck = self.decks[self.master_deck]
            if deck.loaded:
                return deck
        return next((d for d in self.decks if d.loaded and d.playing), None)

    @property
    def master_bpm(self) -> float:
        configured = self.settings.live.master_bpm
        if configured > 0:
            return configured
        master = self.master()
        return master.current_bpm if master else 0.0

    def sync_deck(self, deck_id: int, *, match_phase: bool = True) -> bool:
        master = self.master()
        if master is None or master.id == deck_id:
            return False
        target = self.decks[deck_id]
        target.sync_to(master.current_bpm, match_phase=match_phase,
                       master_beat=master.beat_position)
        return True

    def sync_all(self) -> int:
        master = self.master()
        if master is None:
            return 0
        count = 0
        for deck in self.decks:
            if deck.id != master.id and deck.loaded:
                deck.sync_to(master.current_bpm, master_beat=master.beat_position)
                count += 1
        return count

    # -- recording ----------------------------------------------------------
    def start_recording(self, path: str | Path | None = None) -> Path:
        if path is None:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            path = self.settings.paths.recordings / f"set-{stamp}.wav"
        self._record_path = Path(path)
        self._record_path.parent.mkdir(parents=True, exist_ok=True)
        self._record_chunks.clear()
        self._recording = True
        log.info("recording to %s", self._record_path)
        return self._record_path

    def stop_recording(self) -> Path | None:
        if not self._recording:
            return None
        self._recording = False
        if not self._record_chunks or self._record_path is None:
            return None

        from retrack.audio.io import AudioBuffer, save_audio

        audio = np.concatenate(self._record_chunks, axis=1)
        self._record_chunks.clear()
        save_audio(AudioBuffer(audio, self.sr), self._record_path)
        log.info(
            "recording saved: %s (%.1f s)", self._record_path, audio.shape[1] / self.sr
        )
        return self._record_path

    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def recorded_seconds(self) -> float:
        return sum(c.shape[1] for c in self._record_chunks) / self.sr

    # -- status -------------------------------------------------------------
    def status(self) -> dict:
        return {
            "engine": self.stats.to_dict(),
            "master_bpm": round(self.master_bpm, 2),
            "master_deck": self.master().id if self.master() else None,
            "recording": self._recording,
            "recorded_seconds": round(self.recorded_seconds, 1),
            "mixer": self.mixer.status(),
            "decks": [deck.status() for deck in self.decks],
        }

    def panic(self) -> None:
        """Stop everything immediately. The one control that must always work."""
        for deck in self.decks:
            deck.playing = False
        self.mixer.reset()
        log.warning("PANIC: all decks stopped")

    def close(self) -> None:
        if self._recording:
            self.stop_recording()
        self.stop()
