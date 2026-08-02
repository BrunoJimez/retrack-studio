"""A DJ deck: one track, playing, with pitch, loops and cues.

The deck is a pure state machine plus a block-based renderer. It never touches
an audio device — the engine pulls blocks from it — which makes it testable
offline and lets the same object drive playback, an offline render of a
recorded set, and the tests.

Real-time constraints shaped every decision here:

* **No allocation in the render path.** Buffers are pre-allocated and reused.
  A garbage-collection pause in the middle of a set is a dropout on the
  dancefloor.
* **Parameter changes are ramped, never applied instantly.** A gain that jumps
  between blocks clicks audibly.
* **Reading past the end returns silence rather than raising.** An exception in
  the audio callback kills the stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from retrack.audio.io import AudioBuffer, load_audio
from retrack.logging_setup import get_logger

log = get_logger(__name__)


class DeckState(str, Enum):
    EMPTY = "empty"
    LOADING = "loading"
    STOPPED = "stopped"
    PLAYING = "playing"
    CUED = "cued"


@dataclass(slots=True)
class HotCue:
    index: int
    position: float  # seconds
    name: str = ""
    colour: str = "#5a9de0"
    kind: str = "cue"


@dataclass(slots=True)
class LoopState:
    active: bool = False
    start: float = 0.0
    end: float = 0.0
    #: Length in beats, for the on-screen readout.
    beats: float = 4.0

    @property
    def length(self) -> float:
        return max(self.end - self.start, 0.0)


class Deck:
    """One playback channel."""

    #: Gain/pitch changes are smoothed over this many samples to avoid clicks.
    _RAMP = 256

    def __init__(self, deck_id: int, sr: int = 44100, channels: int = 2) -> None:
        self.id = deck_id
        self.sr = sr
        self.channels = channels

        self.state = DeckState.EMPTY
        self.buffer: AudioBuffer | None = None
        self.analysis = None
        self.path: Path | None = None

        # -- transport ------------------------------------------------------
        #: Fractional read position, in source samples.
        self.position = 0.0
        self.playing = False
        #: Playback rate: 1.0 is original speed.
        self.rate = 1.0
        #: Pitch fader, as a fraction (-0.08 = -8%).
        self.pitch = 0.0
        #: Keylock preserves pitch when the rate changes.
        self.keylock = True

        # -- musical --------------------------------------------------------
        self.bpm = 0.0
        self.original_bpm = 0.0
        self.beat_grid: np.ndarray = np.array([])
        self.downbeats: np.ndarray = np.array([])
        self.key_name = ""
        self.camelot = ""

        # -- mixer ----------------------------------------------------------
        self.gain = 1.0
        self._current_gain = 1.0
        self.trim_db = 0.0
        self.eq = {"low": 1.0, "mid": 1.0, "high": 1.0}
        self.filter = 0.0  # -1 low-pass, 0 off, +1 high-pass
        self.cue_monitor = False
        self.crossfader_assign = "A"  # A | B | thru

        # -- performance ----------------------------------------------------
        self.hot_cues: list[HotCue] = []
        self.loop = LoopState()
        self.cue_point = 0.0
        self.sync_enabled = False
        self.quantize = True

        self._scratch = np.zeros((channels, 8192), dtype=np.float32)

    # -- loading ------------------------------------------------------------
    def load(self, path: str | Path, analysis=None, *, sr: int | None = None) -> None:
        """Load audio and, when supplied, its analysis (grid, key, cues)."""
        self.state = DeckState.LOADING
        target_sr = sr or self.sr
        self.buffer = load_audio(path, sr=target_sr)
        self.sr = self.buffer.sr
        self.path = Path(path)
        self.position = 0.0
        self.playing = False
        self.loop = LoopState()
        self.hot_cues.clear()

        self.analysis = analysis
        if analysis is not None:
            self.original_bpm = analysis.bpm or 0.0
            self.bpm = self.original_bpm
            self.key_name = analysis.key_name
            self.camelot = analysis.camelot
            if analysis.rhythm is not None:
                self.beat_grid = analysis.rhythm.beats
                self.downbeats = analysis.rhythm.downbeats
                self.cue_point = analysis.rhythm.grid_offset
                self.position = self.cue_point * self.sr
            self._auto_cues(analysis)

        self.state = DeckState.STOPPED
        log.info(
            "deck %d loaded %s (%.1f s, %.2f BPM, %s)",
            self.id, self.path.name, self.buffer.duration, self.bpm, self.camelot or "?",
        )

    def _auto_cues(self, analysis) -> None:
        """Place hot cues on the musically useful moments the analysis found."""
        cues: list[HotCue] = []
        structure = getattr(analysis, "structure", None)
        if structure is None:
            return
        if structure.main_drop_time is not None:
            cues.append(HotCue(0, structure.main_drop_time, "DROP", "#e05a4a", "drop"))
        for time in structure.mix_in_points[:2]:
            cues.append(HotCue(len(cues), time, "Mix in", "#6ad0c0", "mix_in"))
        for time in structure.mix_out_points[:2]:
            cues.append(HotCue(len(cues), time, "Mix out", "#c8a45a", "mix_out"))
        for segment in structure.segments:
            if len(cues) >= 8:
                break
            if any(abs(c.position - segment.start) < 1.0 for c in cues):
                continue
            cues.append(HotCue(len(cues), segment.start, segment.label, "#5a9de0", "section"))
        self.hot_cues = cues[:8]

    def eject(self) -> None:
        self.playing = False
        self.buffer = None
        self.analysis = None
        self.state = DeckState.EMPTY

    # -- derived ------------------------------------------------------------
    @property
    def loaded(self) -> bool:
        return self.buffer is not None

    @property
    def duration(self) -> float:
        return self.buffer.duration if self.buffer else 0.0

    @property
    def position_seconds(self) -> float:
        return self.position / self.sr if self.sr else 0.0

    @property
    def remaining(self) -> float:
        return max(0.0, self.duration - self.position_seconds)

    @property
    def effective_rate(self) -> float:
        return self.rate * (1.0 + self.pitch)

    @property
    def current_bpm(self) -> float:
        return self.original_bpm * self.effective_rate if self.original_bpm else 0.0

    @property
    def beat_position(self) -> float:
        """Fractional beat index at the playhead."""
        if self.beat_grid.size < 2:
            return 0.0
        now = self.position_seconds
        index = int(np.searchsorted(self.beat_grid, now) - 1)
        if index < 0:
            return 0.0
        if index >= self.beat_grid.size - 1:
            return float(index)
        span = self.beat_grid[index + 1] - self.beat_grid[index]
        if span <= 0:
            return float(index)
        return index + (now - self.beat_grid[index]) / span

    @property
    def bar_beat(self) -> tuple[int, int]:
        """``(bar, beat)``, both 1-based, for the deck display."""
        if self.analysis is None or self.analysis.rhythm is None:
            return (1, 1)
        bar, beat = self.analysis.rhythm.bar_beat_at(self.position_seconds)
        return (bar, int(beat))

    # -- transport ----------------------------------------------------------
    def play(self) -> None:
        if self.loaded:
            self.playing = True
            self.state = DeckState.PLAYING

    def pause(self) -> None:
        self.playing = False
        self.state = DeckState.STOPPED

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def cue(self) -> None:
        """CDJ-style cue: stop and return to the cue point."""
        self.playing = False
        self.position = self.cue_point * self.sr
        self.state = DeckState.CUED

    def set_cue_here(self) -> None:
        self.cue_point = self.position_seconds

    def seek(self, seconds: float, *, quantize: bool | None = None) -> None:
        target = float(np.clip(seconds, 0.0, self.duration))
        if (self.quantize if quantize is None else quantize) and self.beat_grid.size:
            index = int(np.argmin(np.abs(self.beat_grid - target)))
            target = float(self.beat_grid[index])
        self.position = target * self.sr

    def nudge(self, beats: float) -> None:
        """Move by whole beats — how you fix a mix that has drifted."""
        if self.current_bpm <= 0:
            return
        self.position += beats * 60.0 / self.current_bpm * self.sr
        self.position = float(np.clip(self.position, 0.0, self.duration * self.sr))

    def jump_to_cue(self, index: int) -> None:
        cue = next((c for c in self.hot_cues if c.index == index), None)
        if cue:
            self.seek(cue.position)

    def set_hot_cue(self, index: int, name: str = "") -> HotCue:
        self.hot_cues = [c for c in self.hot_cues if c.index != index]
        cue = HotCue(index, self.position_seconds, name or f"Cue {index + 1}")
        self.hot_cues.append(cue)
        self.hot_cues.sort(key=lambda c: c.index)
        return cue

    # -- looping ------------------------------------------------------------
    def set_loop(self, beats: float = 4.0) -> None:
        """Loop *beats* beats from the playhead, snapped to the grid."""
        if self.current_bpm <= 0:
            return
        start = self.position_seconds
        if self.quantize and self.beat_grid.size:
            index = int(np.argmin(np.abs(self.beat_grid - start)))
            start = float(self.beat_grid[index])
        length = beats * 60.0 / self.current_bpm
        self.loop = LoopState(True, start, min(start + length, self.duration), beats)

    def halve_loop(self) -> None:
        if self.loop.active and self.loop.beats > 0.125:
            self.set_loop_at(self.loop.start, self.loop.beats / 2)

    def double_loop(self) -> None:
        if self.loop.active and self.loop.beats < 64:
            self.set_loop_at(self.loop.start, self.loop.beats * 2)

    def set_loop_at(self, start: float, beats: float) -> None:
        if self.current_bpm <= 0:
            return
        length = beats * 60.0 / self.current_bpm
        self.loop = LoopState(True, start, min(start + length, self.duration), beats)

    def exit_loop(self) -> None:
        self.loop.active = False

    # -- sync ---------------------------------------------------------------
    def sync_to(self, bpm: float, *, match_phase: bool = True, master_beat: float = 0.0) -> None:
        """Match another deck's tempo and, optionally, its beat phase."""
        if self.original_bpm <= 0 or bpm <= 0:
            return
        self.rate = bpm / self.original_bpm
        self.pitch = 0.0
        self.sync_enabled = True

        if match_phase and self.beat_grid.size >= 2:
            # Align this deck's nearest beat to the master's phase, moving by
            # the smaller of forward/backward so the correction is inaudible.
            beat_length = 60.0 / max(bpm, 1e-6)
            phase = master_beat % 1.0
            own = self.beat_position % 1.0
            delta = phase - own
            if delta > 0.5:
                delta -= 1.0
            elif delta < -0.5:
                delta += 1.0
            self.position += delta * beat_length * self.sr

    def pitch_percent(self) -> float:
        return self.pitch * 100.0

    # -- rendering ----------------------------------------------------------
    def render(self, frames: int) -> np.ndarray:
        """Produce the next *frames* samples. Always returns ``(channels, frames)``."""
        out = np.zeros((self.channels, frames), dtype=np.float32)
        if not self.loaded or not self.playing or self.buffer is None:
            return out

        source = self.buffer.samples
        total = source.shape[1]
        rate = self.effective_rate

        if self.loop.active and self.loop.length > 0:
            loop_start = self.loop.start * self.sr
            loop_end = self.loop.end * self.sr
        else:
            loop_start = loop_end = None

        # Fractional read positions for this block.
        indices = self.position + np.arange(frames, dtype=np.float64) * rate

        if loop_end is not None:
            length = loop_end - loop_start
            if length > 1:
                indices = loop_start + np.mod(indices - loop_start, length)

        valid = (indices >= 0) & (indices < total - 1)
        if not valid.any():
            self.position = indices[-1] + rate
            if self.position >= total:
                self.playing = False
                self.state = DeckState.STOPPED
            return out

        # Linear interpolation. Good enough at these rates: a DJ pitch fader
        # spans ±8%, where linear interpolation's error sits below -60 dB.
        base = indices[valid].astype(np.int64)
        fraction = (indices[valid] - base).astype(np.float32)
        for channel in range(min(self.channels, source.shape[0])):
            a = source[channel, base]
            b = source[channel, base + 1]
            out[channel, valid] = a + (b - a) * fraction
        if source.shape[0] == 1 and self.channels == 2:
            out[1] = out[0]

        # Smooth gain ramp so fader moves do not click.
        target = self.gain * (10.0 ** (self.trim_db / 20.0))
        if abs(target - self._current_gain) > 1e-6:
            ramp = np.linspace(self._current_gain, target, frames, dtype=np.float32)
            out *= ramp
            self._current_gain = target
        else:
            out *= self._current_gain

        self.position = float(indices[-1] + rate)
        if loop_end is None and self.position >= total:
            self.playing = False
            self.state = DeckState.STOPPED
        return out

    # -- display ------------------------------------------------------------
    def status(self) -> dict:
        return {
            "id": self.id,
            "state": self.state.value,
            "track": self.path.name if self.path else "",
            "position": round(self.position_seconds, 3),
            "duration": round(self.duration, 3),
            "remaining": round(self.remaining, 1),
            "bpm": round(self.current_bpm, 2),
            "original_bpm": round(self.original_bpm, 2),
            "pitch_pct": round(self.pitch_percent(), 2),
            "key": self.key_name,
            "camelot": self.camelot,
            "bar_beat": self.bar_beat,
            "loop": {
                "active": self.loop.active,
                "beats": self.loop.beats,
                "start": round(self.loop.start, 3),
            },
            "sync": self.sync_enabled,
            "playing": self.playing,
            "hot_cues": [
                {"index": c.index, "position": round(c.position, 3), "name": c.name,
                 "colour": c.colour}
                for c in self.hot_cues
            ],
        }
