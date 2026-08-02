"""The data contract for every analysis result.

Two rules hold across this module:

1. **Every estimate carries a confidence and a method name.** Reverse
   engineering is inference. A BPM of 128.0 from a clean four-on-the-floor kick
   and a BPM of 128.0 guessed from a rubato piano intro are not the same claim,
   and the UI must be able to tell them apart.
2. **Everything is JSON-serialisable.** ``to_dict`` on every class, NumPy
   arrays converted to lists at the boundary. That is what makes the analysis
   cache, the reports and the project exporters all share one code path.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any

import numpy as np

from retrack.version import CACHE_SCHEMA_VERSION

# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------


class Confidence(float, Enum):
    """Named confidence bands, so prose and colour coding stay consistent."""

    CERTAIN = 0.95
    HIGH = 0.80
    MEDIUM = 0.60
    LOW = 0.35
    GUESS = 0.15

    @staticmethod
    def label(value: float) -> str:
        if value >= 0.90:
            return "certain"
        if value >= 0.75:
            return "high"
        if value >= 0.55:
            return "medium"
        if value >= 0.30:
            return "low"
        return "speculative"


def _clean(value: Any) -> Any:
    """Recursively make *value* JSON-safe."""
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        item = value.item()
        return None if isinstance(item, float) and not math.isfinite(item) else item
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else round(value, 6)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        if hasattr(value, "to_dict"):
            return value.to_dict()
        return {f.name: _clean(getattr(value, f.name)) for f in fields(value)}
    return value


@dataclass(slots=True)
class Estimate:
    """A single measured quantity with provenance."""

    value: Any
    confidence: float = 0.5
    method: str = "unknown"
    #: Runner-up hypotheses, best first: ``[(value, confidence), ...]``.
    alternatives: list[tuple[Any, float]] = field(default_factory=list)
    notes: str = ""

    @property
    def confidence_label(self) -> str:
        return Confidence.label(self.confidence)

    def to_dict(self) -> dict:
        return {
            "value": _clean(self.value),
            "confidence": round(float(self.confidence), 4),
            "confidence_label": self.confidence_label,
            "method": self.method,
            "alternatives": [
                {"value": _clean(v), "confidence": round(float(c), 4)}
                for v, c in self.alternatives
            ],
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Rhythm
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TimeSignature:
    numerator: int = 4
    denominator: int = 4
    confidence: float = 0.5

    def __str__(self) -> str:
        return f"{self.numerator}/{self.denominator}"

    @property
    def beats_per_bar(self) -> int:
        return self.numerator

    def to_dict(self) -> dict:
        return {
            "numerator": self.numerator,
            "denominator": self.denominator,
            "label": str(self),
            "confidence": round(self.confidence, 4),
        }


@dataclass(slots=True)
class TempoChange:
    """A tempo plateau. Constant-tempo tracks have exactly one."""

    time: float
    bpm: float
    confidence: float = 0.5

    def to_dict(self) -> dict:
        return {
            "time": round(self.time, 4),
            "bpm": round(self.bpm, 3),
            "confidence": round(self.confidence, 4),
        }


@dataclass(slots=True)
class RhythmAnalysis:
    """Tempo grid and groove."""

    bpm: Estimate
    beats: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    downbeats: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    beat_strength: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    time_signature: TimeSignature = field(default_factory=TimeSignature)
    tempo_changes: list[TempoChange] = field(default_factory=list)

    #: Offset of the first downbeat, in seconds. This is the "phase" a DJ
    #: needs to beatmatch, and the anchor for every bar number in the project.
    grid_offset: float = 0.0
    #: True when tempo deviation across the track is under 0.5 BPM — i.e. the
    #: track was produced to a fixed DAW grid rather than played live.
    is_constant_tempo: bool = True
    tempo_stability: float = 1.0

    #: Swing ratio: 0.5 = straight, 0.667 = triplet swing, >0.7 = hard shuffle.
    swing_ratio: float = 0.5
    swing_confidence: float = 0.0
    #: Micro-timing deviation of onsets from the grid, in ms (RMS).
    groove_deviation_ms: float = 0.0
    #: Onset density per second, and per band.
    onset_rate: float = 0.0

    onsets: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    onset_envelope: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    onset_times: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)

    @property
    def bar_duration(self) -> float:
        bpm = float(self.bpm.value) or 120.0
        return self.time_signature.beats_per_bar * 60.0 / bpm

    @property
    def beat_duration(self) -> float:
        bpm = float(self.bpm.value) or 120.0
        return 60.0 / bpm

    @property
    def bar_count(self) -> int:
        return len(self.downbeats)

    def beat_index_at(self, time: float) -> int:
        """Index of the beat at or before *time*."""
        if self.beats.size == 0:
            return 0
        return int(np.searchsorted(self.beats, time, side="right") - 1)

    def bar_beat_at(self, time: float) -> tuple[int, float]:
        """``(bar_number, beat_within_bar)``, both 1-based, for *time*."""
        if self.downbeats.size == 0:
            beat = time / self.beat_duration
            return int(beat // self.time_signature.beats_per_bar) + 1, (
                beat % self.time_signature.beats_per_bar
            ) + 1
        bar_idx = int(np.searchsorted(self.downbeats, time, side="right") - 1)
        bar_idx = max(0, bar_idx)
        bar_start = float(self.downbeats[bar_idx])
        position = (time - bar_start) / self.beat_duration
        return bar_idx + 1, position + 1.0

    def time_at_bar(self, bar: int) -> float:
        """Seconds at the start of 1-based *bar*, extrapolating past the end."""
        idx = bar - 1
        if 0 <= idx < len(self.downbeats):
            return float(self.downbeats[idx])
        if len(self.downbeats) >= 2:
            step = float(np.median(np.diff(self.downbeats)))
            return float(self.downbeats[0]) + idx * step
        return self.grid_offset + idx * self.bar_duration

    def quantize(self, time: float, division: float = 1.0) -> float:
        """Snap *time* to the nearest ``division`` of a beat (0.25 = 16th)."""
        step = self.beat_duration * division
        if step <= 0:
            return time
        return self.grid_offset + round((time - self.grid_offset) / step) * step

    def to_dict(self) -> dict:
        return {
            "bpm": self.bpm.to_dict(),
            "beats": _clean(self.beats),
            "downbeats": _clean(self.downbeats),
            "time_signature": self.time_signature.to_dict(),
            "tempo_changes": [t.to_dict() for t in self.tempo_changes],
            "grid_offset": round(self.grid_offset, 5),
            "is_constant_tempo": bool(self.is_constant_tempo),
            "tempo_stability": round(self.tempo_stability, 4),
            "swing_ratio": round(self.swing_ratio, 4),
            "swing_confidence": round(self.swing_confidence, 4),
            "groove_deviation_ms": round(self.groove_deviation_ms, 3),
            "onset_rate": round(self.onset_rate, 3),
            "bar_count": self.bar_count,
            "onsets": _clean(self.onsets),
        }


# ---------------------------------------------------------------------------
# Tonal
# ---------------------------------------------------------------------------

#: Camelot wheel, the notation DJs actually use for harmonic mixing.
CAMELOT: dict[tuple[int, str], str] = {
    (0, "major"): "8B", (0, "minor"): "5A",     # C / Am
    (1, "major"): "3B", (1, "minor"): "12A",    # Db / Bbm
    (2, "major"): "10B", (2, "minor"): "7A",    # D / Bm
    (3, "major"): "5B", (3, "minor"): "2A",     # Eb / Cm
    (4, "major"): "12B", (4, "minor"): "9A",    # E / C#m
    (5, "major"): "7B", (5, "minor"): "4A",     # F / Dm
    (6, "major"): "2B", (6, "minor"): "11A",    # Gb / Ebm
    (7, "major"): "9B", (7, "minor"): "6A",     # G / Em
    (8, "major"): "4B", (8, "minor"): "1A",     # Ab / Fm
    (9, "major"): "11B", (9, "minor"): "8A",    # A / F#m
    (10, "major"): "6B", (10, "minor"): "3A",   # Bb / Gm
    (11, "major"): "1B", (11, "minor"): "10A",  # B / G#m
}

PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@dataclass(slots=True)
class Chord:
    time: float
    duration: float
    root: int  # pitch class 0-11
    quality: str  # maj | min | dim | aug | maj7 | min7 | dom7 | sus2 | sus4 | ...
    confidence: float = 0.5
    bass: int | None = None  # pitch class of the bass note, for slash chords

    @property
    def label(self) -> str:
        name = PITCH_CLASSES[self.root % 12]
        suffix = {
            "maj": "", "min": "m", "dim": "dim", "aug": "aug",
            "maj7": "maj7", "min7": "m7", "dom7": "7", "min7b5": "m7b5",
            "sus2": "sus2", "sus4": "sus4", "dim7": "dim7", "min6": "m6", "maj6": "6",
            "min9": "m9", "maj9": "maj9", "dom9": "9", "add9": "add9",
        }.get(self.quality, self.quality)
        base = f"{name}{suffix}"
        if self.bass is not None and self.bass % 12 != self.root % 12:
            base += f"/{PITCH_CLASSES[self.bass % 12]}"
        return base

    @property
    def end(self) -> float:
        return self.time + self.duration

    def to_dict(self) -> dict:
        return {
            "time": round(self.time, 4),
            "duration": round(self.duration, 4),
            "root": self.root,
            "quality": self.quality,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "bass": self.bass,
        }


@dataclass(slots=True)
class TonalAnalysis:
    key: Estimate  # value = (root:int, mode:str)
    chroma: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    chroma_mean: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    chords: list[Chord] = field(default_factory=list)
    #: Key changes: ``[(time, root, mode, confidence), ...]``.
    key_changes: list[tuple[float, int, str, float]] = field(default_factory=list)
    #: Reference pitch in Hz. Tracks tuned to 432 Hz or pitched-up rips deviate.
    tuning_hz: float = 440.0
    tuning_cents_offset: float = 0.0
    #: Fraction of frames whose chroma matches the detected diatonic scale.
    scale_conformity: float = 0.0
    #: Detected scale/mode beyond simple major/minor.
    mode_name: str = "unknown"
    #: Pitch-class histogram normalised to sum 1.
    pitch_class_distribution: np.ndarray = field(
        default_factory=lambda: np.zeros(12), repr=False
    )

    @property
    def key_root(self) -> int:
        value = self.key.value
        return int(value[0]) if isinstance(value, (tuple, list)) and value else 0

    @property
    def key_mode(self) -> str:
        value = self.key.value
        return str(value[1]) if isinstance(value, (tuple, list)) and len(value) > 1 else "major"

    @property
    def key_name(self) -> str:
        name = PITCH_CLASSES[self.key_root % 12]
        return f"{name} {'minor' if self.key_mode == 'minor' else 'major'}"

    @property
    def camelot(self) -> str:
        return CAMELOT.get((self.key_root % 12, self.key_mode), "?")

    @property
    def open_key(self) -> str:
        """Open Key notation (used by Traktor and Mixed In Key)."""
        camelot = self.camelot
        if camelot == "?":
            return "?"
        number, letter = int(camelot[:-1]), camelot[-1]
        open_number = (number + 5 - 1) % 12 + 1
        return f"{open_number}{'d' if letter == 'B' else 'm'}"

    def compatible_camelot(self) -> list[str]:
        """Keys that mix harmonically: same, ±1 on the wheel, relative mode."""
        camelot = self.camelot
        if camelot == "?":
            return []
        number, letter = int(camelot[:-1]), camelot[-1]
        other = "A" if letter == "B" else "B"
        return [
            camelot,
            f"{number % 12 + 1}{letter}",
            f"{(number - 2) % 12 + 1}{letter}",
            f"{number}{other}",
        ]

    def chord_progression_labels(self, limit: int | None = None) -> list[str]:
        labels = [c.label for c in self.chords]
        return labels[:limit] if limit else labels

    def roman_numerals(self) -> list[str]:
        """Chords as roman numerals relative to the detected key."""
        major_map = ("I", "bII", "II", "bIII", "III", "IV", "bV", "V", "bVI", "VI", "bVII", "VII")
        out = []
        for chord in self.chords:
            degree = (chord.root - self.key_root) % 12
            numeral = major_map[degree]
            if chord.quality.startswith("min"):
                numeral = numeral.lower()
            elif chord.quality.startswith("dim"):
                numeral = numeral.lower() + "°"
            if "7" in chord.quality:
                numeral += "7"
            out.append(numeral)
        return out

    def to_dict(self) -> dict:
        return {
            "key": self.key.to_dict(),
            "key_name": self.key_name,
            "camelot": self.camelot,
            "open_key": self.open_key,
            "compatible_camelot": self.compatible_camelot(),
            "mode_name": self.mode_name,
            "tuning_hz": round(self.tuning_hz, 2),
            "tuning_cents_offset": round(self.tuning_cents_offset, 2),
            "scale_conformity": round(self.scale_conformity, 4),
            "chords": [c.to_dict() for c in self.chords],
            "chord_progression": self.chord_progression_labels(64),
            "roman_numerals": self.roman_numerals()[:64],
            "key_changes": [
                {
                    "time": round(t, 3),
                    "key": f"{PITCH_CLASSES[r % 12]} {m}",
                    "confidence": round(c, 3),
                }
                for t, r, m, c in self.key_changes
            ],
            "pitch_class_distribution": _clean(self.pitch_class_distribution),
            "chroma_mean": _clean(self.chroma_mean),
        }


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------

#: Functional labels. The first eight match the All-In-One / Harmonix
#: vocabulary; the rest are electronic-music specific and are what a DJ
#: actually cares about when planning a mix.
SEGMENT_LABELS = (
    "intro", "verse", "chorus", "bridge", "break", "inst", "solo", "outro",
    "buildup", "drop", "breakdown", "fill", "transition",
)


@dataclass(slots=True)
class Segment:
    start: float
    end: float
    label: str
    confidence: float = 0.5
    #: Letter identity for repeated material: all "A" segments are the same part.
    cluster: str = "A"
    #: Bar number (1-based) where this segment starts.
    start_bar: int = 1
    bar_length: int = 0
    #: Mean loudness in LUFS and spectral centroid, for the energy curve.
    loudness_lufs: float = 0.0
    energy: float = 0.0
    brightness: float = 0.0
    #: Which stems are active here.
    active_stems: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 4),
            "end": round(self.end, 4),
            "duration": round(self.duration, 4),
            "label": self.label,
            "cluster": self.cluster,
            "confidence": round(self.confidence, 4),
            "start_bar": self.start_bar,
            "bar_length": self.bar_length,
            "loudness_lufs": round(self.loudness_lufs, 2),
            "energy": round(self.energy, 4),
            "brightness": round(self.brightness, 2),
            "active_stems": list(self.active_stems),
        }


@dataclass(slots=True)
class StructureAnalysis:
    segments: list[Segment] = field(default_factory=list)
    #: Normalised 0-1 energy over time, and its time axis.
    energy_curve: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    energy_times: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    #: Self-similarity novelty peaks used to place boundaries.
    novelty: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    #: Arrangement in "8 bars intro, 16 bars build..." form.
    form: str = ""
    #: Repetition map: cluster -> list of segment indices.
    repetitions: dict[str, list[int]] = field(default_factory=dict)
    #: Points a DJ can safely mix in/out of, in seconds.
    mix_in_points: list[float] = field(default_factory=list)
    mix_out_points: list[float] = field(default_factory=list)
    #: The single biggest energy jump — usually the main drop.
    main_drop_time: float | None = None

    def segment_at(self, time: float) -> Segment | None:
        for seg in self.segments:
            if seg.start <= time < seg.end:
                return seg
        return self.segments[-1] if self.segments else None

    def to_dict(self) -> dict:
        return {
            "segments": [s.to_dict() for s in self.segments],
            "form": self.form,
            "repetitions": {k: list(v) for k, v in self.repetitions.items()},
            "mix_in_points": [round(t, 3) for t in self.mix_in_points],
            "mix_out_points": [round(t, 3) for t in self.mix_out_points],
            "main_drop_time": (
                round(self.main_drop_time, 3) if self.main_drop_time is not None else None
            ),
            "energy_curve": _clean(self.energy_curve[::4]) if self.energy_curve.size else [],
        }


# ---------------------------------------------------------------------------
# Stems, notes and drums
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class StemInfo:
    name: str
    path: str | None = None
    #: Fraction of total energy this stem accounts for.
    energy_share: float = 0.0
    loudness_lufs: float = 0.0
    peak_dbfs: float = 0.0
    #: Time ranges where the stem is audible.
    active_regions: list[tuple[float, float]] = field(default_factory=list)
    #: Dominant frequency range, in Hz.
    freq_low: float = 20.0
    freq_high: float = 20000.0
    stereo_width: float = 0.0
    method: str = "unknown"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "path": self.path,
            "energy_share": round(self.energy_share, 4),
            "loudness_lufs": round(self.loudness_lufs, 2),
            "peak_dbfs": round(self.peak_dbfs, 2),
            "active_regions": [[round(a, 3), round(b, 3)] for a, b in self.active_regions],
            "freq_range": [round(self.freq_low, 1), round(self.freq_high, 1)],
            "stereo_width": round(self.stereo_width, 4),
            "method": self.method,
        }


@dataclass(slots=True)
class Note:
    """One transcribed note. The unit the piano roll and MIDI export share."""

    start: float
    duration: float
    pitch: int  # MIDI note number
    velocity: int = 90
    confidence: float = 0.5
    #: Detected pitch bend in cents, for slides and 303-style glides.
    bend_cents: float = 0.0

    @property
    def end(self) -> float:
        return self.start + self.duration

    @property
    def pitch_class(self) -> int:
        return self.pitch % 12

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 5),
            "duration": round(self.duration, 5),
            "pitch": int(self.pitch),
            "velocity": int(self.velocity),
            "confidence": round(self.confidence, 3),
            "bend_cents": round(self.bend_cents, 2),
        }


#: General MIDI percussion mapping for the drum classes we detect.
DRUM_GM_NOTES = {
    "kick": 36, "snare": 38, "clap": 39, "rimshot": 37,
    "closed_hat": 42, "pedal_hat": 44, "open_hat": 46,
    "low_tom": 45, "mid_tom": 47, "high_tom": 50,
    "crash": 49, "ride": 51, "shaker": 70, "cowbell": 56, "perc": 63,
}


@dataclass(slots=True)
class DrumHit:
    time: float
    kind: str  # key of DRUM_GM_NOTES
    velocity: float = 0.8  # 0-1
    confidence: float = 0.5
    #: Deviation from the quantised grid position, in milliseconds.
    grid_offset_ms: float = 0.0

    @property
    def midi_note(self) -> int:
        return DRUM_GM_NOTES.get(self.kind, 63)

    def to_dict(self) -> dict:
        return {
            "time": round(self.time, 5),
            "kind": self.kind,
            "velocity": round(self.velocity, 3),
            "confidence": round(self.confidence, 3),
            "grid_offset_ms": round(self.grid_offset_ms, 2),
            "midi_note": self.midi_note,
        }


@dataclass(slots=True)
class DrumAnalysis:
    hits: list[DrumHit] = field(default_factory=list)
    #: One-bar pattern per drum class as a 16-step grid of velocities.
    patterns: dict[str, list[float]] = field(default_factory=dict)
    #: Named pattern family, e.g. "four-on-the-floor", "breakbeat", "half-time".
    groove_name: str = "unknown"
    groove_confidence: float = 0.0
    steps_per_bar: int = 16
    #: Per-class humanisation: RMS deviation from grid, in ms.
    humanisation_ms: dict[str, float] = field(default_factory=dict)

    def hits_of(self, kind: str) -> list[DrumHit]:
        return [h for h in self.hits if h.kind == kind]

    def to_dict(self) -> dict:
        return {
            "hit_count": len(self.hits),
            "hits": [h.to_dict() for h in self.hits],
            "patterns": {k: [round(v, 3) for v in vals] for k, vals in self.patterns.items()},
            "groove_name": self.groove_name,
            "groove_confidence": round(self.groove_confidence, 3),
            "steps_per_bar": self.steps_per_bar,
            "humanisation_ms": {k: round(v, 2) for k, v in self.humanisation_ms.items()},
        }


@dataclass(slots=True)
class MelodicPart:
    """Transcribed pitched content for one stem."""

    name: str
    notes: list[Note] = field(default_factory=list)
    #: Estimated register, for choosing an instrument on export.
    pitch_low: int = 0
    pitch_high: int = 127
    polyphony: float = 1.0
    #: monophonic lead / pad / bassline / arpeggio / chords / stab
    role: str = "unknown"
    confidence: float = 0.5

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "note_count": len(self.notes),
            "notes": [n.to_dict() for n in self.notes],
            "pitch_range": [self.pitch_low, self.pitch_high],
            "polyphony": round(self.polyphony, 2),
            "role": self.role,
            "confidence": round(self.confidence, 3),
        }


# ---------------------------------------------------------------------------
# Timbre, mix and sound design
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TimbreAnalysis:
    mfcc_mean: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    mfcc_std: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    spectral_centroid_hz: float = 0.0
    spectral_bandwidth_hz: float = 0.0
    spectral_rolloff_hz: float = 0.0
    spectral_flatness: float = 0.0
    zero_crossing_rate: float = 0.0
    #: Energy per STANDARD_BANDS band, normalised to sum 1.
    band_balance: dict[str, float] = field(default_factory=dict)
    #: A compact embedding used for similarity search in the authorship module.
    embedding: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    #: Human-readable timbre descriptors, e.g. ["dark", "wide", "percussive"].
    descriptors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "spectral_centroid_hz": round(self.spectral_centroid_hz, 1),
            "spectral_bandwidth_hz": round(self.spectral_bandwidth_hz, 1),
            "spectral_rolloff_hz": round(self.spectral_rolloff_hz, 1),
            "spectral_flatness": round(self.spectral_flatness, 4),
            "zero_crossing_rate": round(self.zero_crossing_rate, 5),
            "band_balance": {k: round(v, 4) for k, v in self.band_balance.items()},
            "descriptors": list(self.descriptors),
            "mfcc_mean": _clean(self.mfcc_mean),
        }


@dataclass(slots=True)
class EffectGuess:
    """An inferred processing stage, with the evidence that produced it."""

    name: str  # reverb | delay | sidechain | distortion | chorus | filter | limiter ...
    confidence: float = 0.5
    parameters: dict[str, float | str] = field(default_factory=dict)
    evidence: str = ""
    #: Where in the chain it most likely sits: 0 = first.
    order: int = 0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "confidence": round(self.confidence, 3),
            "parameters": _clean(self.parameters),
            "evidence": self.evidence,
            "order": self.order,
        }


@dataclass(slots=True)
class MixAnalysis:
    loudness: dict[str, Any] = field(default_factory=dict)
    stereo_width: float = 0.0
    #: Correlation between L and R. Near 1 = mono, near 0 = wide, <0 = phase issues.
    phase_correlation: float = 1.0
    #: Stereo width per band — reveals a "mono below 120 Hz" mastering decision.
    width_per_band: dict[str, float] = field(default_factory=dict)
    #: Spectral tilt in dB/octave. Negative = darker than pink noise.
    spectral_tilt_db_oct: float = 0.0
    #: Estimated master-bus chain, in order.
    master_chain: list[EffectGuess] = field(default_factory=list)
    #: Per-stem effect guesses.
    stem_chains: dict[str, list[EffectGuess]] = field(default_factory=dict)
    #: Detected sidechain ducking: source -> (target, depth_db, release_ms).
    sidechain: list[dict[str, Any]] = field(default_factory=list)
    dc_offset: float = 0.0
    clipping_samples: int = 0
    #: Estimated bit depth and whether the source was lossy-encoded.
    inferred_bit_depth: int | None = None
    lossy_cutoff_hz: float | None = None
    codec_guess: str | None = None

    def to_dict(self) -> dict:
        return {
            "loudness": _clean(self.loudness),
            "stereo_width": round(self.stereo_width, 4),
            "phase_correlation": round(self.phase_correlation, 4),
            "width_per_band": {k: round(v, 4) for k, v in self.width_per_band.items()},
            "spectral_tilt_db_oct": round(self.spectral_tilt_db_oct, 3),
            "master_chain": [e.to_dict() for e in self.master_chain],
            "stem_chains": {k: [e.to_dict() for e in v] for k, v in self.stem_chains.items()},
            "sidechain": _clean(self.sidechain),
            "dc_offset": round(self.dc_offset, 6),
            "clipping_samples": int(self.clipping_samples),
            "inferred_bit_depth": self.inferred_bit_depth,
            "lossy_cutoff_hz": (
                round(self.lossy_cutoff_hz, 1) if self.lossy_cutoff_hz else None
            ),
            "codec_guess": self.codec_guess,
        }


@dataclass(slots=True)
class SoundDesignGuess:
    """Reconstruction hypothesis for how one sound was synthesised."""

    stem: str
    #: subtractive | fm | wavetable | sample | additive | granular | acoustic
    synthesis_type: str = "unknown"
    confidence: float = 0.3
    oscillators: list[dict[str, Any]] = field(default_factory=list)
    #: ADSR in seconds (a/d/r) and 0-1 (s).
    attack: float = 0.01
    decay: float = 0.1
    sustain: float = 0.7
    release: float = 0.2
    filter_type: str = "lowpass"
    filter_cutoff_hz: float = 20000.0
    filter_resonance: float = 0.0
    #: True when the cutoff moves over the note's lifetime.
    filter_envelope: bool = False
    unison_voices: int = 1
    detune_cents: float = 0.0
    #: Free-text recipe a producer can follow.
    recipe: str = ""

    def to_dict(self) -> dict:
        return {
            "stem": self.stem,
            "synthesis_type": self.synthesis_type,
            "confidence": round(self.confidence, 3),
            "oscillators": _clean(self.oscillators),
            "adsr": {
                "attack": round(self.attack, 4),
                "decay": round(self.decay, 4),
                "sustain": round(self.sustain, 4),
                "release": round(self.release, 4),
            },
            "filter": {
                "type": self.filter_type,
                "cutoff_hz": round(self.filter_cutoff_hz, 1),
                "resonance": round(self.filter_resonance, 3),
                "envelope": self.filter_envelope,
            },
            "unison_voices": self.unison_voices,
            "detune_cents": round(self.detune_cents, 2),
            "recipe": self.recipe,
        }


# ---------------------------------------------------------------------------
# Lyrics
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LyricLine:
    start: float
    end: float
    text: str
    confidence: float = 0.5
    words: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "confidence": round(self.confidence, 3),
            "words": _clean(self.words),
        }


@dataclass(slots=True)
class LyricsAnalysis:
    lines: list[LyricLine] = field(default_factory=list)
    language: str = "unknown"
    language_confidence: float = 0.0
    #: True when the vocal stem is mostly non-lexical (ahs, chops, vocoder).
    is_instrumental: bool = True
    model: str = "none"
    #: Repeated lines — the hook.
    hook_candidates: list[str] = field(default_factory=list)
    word_count: int = 0

    @property
    def full_text(self) -> str:
        return "\n".join(line.text.strip() for line in self.lines if line.text.strip())

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "language_confidence": round(self.language_confidence, 3),
            "is_instrumental": self.is_instrumental,
            "model": self.model,
            "word_count": self.word_count,
            "hook_candidates": list(self.hook_candidates),
            "lines": [line.to_dict() for line in self.lines],
            "full_text": self.full_text,
        }


# ---------------------------------------------------------------------------
# The complete result
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TrackAnalysis:
    """Everything RETRACK knows about one audio file."""

    source_path: str
    duration: float
    sample_rate: int
    channels: int
    cache_key: str = ""
    schema_version: int = CACHE_SCHEMA_VERSION

    title: str = ""
    artist: str = ""
    metadata: dict[str, str] = field(default_factory=dict)

    rhythm: RhythmAnalysis | None = None
    tonal: TonalAnalysis | None = None
    structure: StructureAnalysis | None = None
    timbre: TimbreAnalysis | None = None
    mix: MixAnalysis | None = None
    drums: DrumAnalysis | None = None
    lyrics: LyricsAnalysis | None = None

    stems: dict[str, StemInfo] = field(default_factory=dict)
    parts: dict[str, MelodicPart] = field(default_factory=dict)
    sound_design: list[SoundDesignGuess] = field(default_factory=list)

    #: Genre guesses: ``[(name, probability), ...]``, best first.
    genre: list[tuple[str, float]] = field(default_factory=list)
    #: Mood/energy descriptors.
    mood: list[str] = field(default_factory=list)
    #: Overall danceability-style score, 0-1.
    energy_level: float = 0.5

    #: Wall-clock seconds each stage took, for the profiling panel.
    timings: dict[str, float] = field(default_factory=dict)
    #: Which backend actually ran for each stage.
    backends: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    analysed_at: str = ""

    # -- convenience --------------------------------------------------------
    @property
    def bpm(self) -> float:
        return float(self.rhythm.bpm.value) if self.rhythm else 0.0

    @property
    def key_name(self) -> str:
        return self.tonal.key_name if self.tonal else "unknown"

    @property
    def camelot(self) -> str:
        return self.tonal.camelot if self.tonal else "?"

    @property
    def display_name(self) -> str:
        if self.artist and self.title:
            return f"{self.artist} — {self.title}"
        return self.title or self.source_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]

    def headline(self) -> str:
        parts = [f"{self.bpm:.1f} BPM", self.key_name, f"{self.camelot}"]
        if self.rhythm:
            parts.append(str(self.rhythm.time_signature))
        if self.structure and self.structure.segments:
            parts.append(f"{len(self.structure.segments)} sections")
        return "  |  ".join(parts)

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "source_path": self.source_path,
            "cache_key": self.cache_key,
            "title": self.title,
            "artist": self.artist,
            "duration": round(self.duration, 3),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "metadata": dict(self.metadata),
            "headline": self.headline(),
            "rhythm": self.rhythm.to_dict() if self.rhythm else None,
            "tonal": self.tonal.to_dict() if self.tonal else None,
            "structure": self.structure.to_dict() if self.structure else None,
            "timbre": self.timbre.to_dict() if self.timbre else None,
            "mix": self.mix.to_dict() if self.mix else None,
            "drums": self.drums.to_dict() if self.drums else None,
            "lyrics": self.lyrics.to_dict() if self.lyrics else None,
            "stems": {k: v.to_dict() for k, v in self.stems.items()},
            "parts": {k: v.to_dict() for k, v in self.parts.items()},
            "sound_design": [s.to_dict() for s in self.sound_design],
            "genre": [{"name": n, "probability": round(p, 4)} for n, p in self.genre],
            "mood": list(self.mood),
            "energy_level": round(self.energy_level, 4),
            "timings": {k: round(v, 3) for k, v in self.timings.items()},
            "backends": dict(self.backends),
            "warnings": list(self.warnings),
            "analysed_at": self.analysed_at,
        }

    def summary_lines(self) -> list[str]:
        lines = [f"{self.display_name}", f"  {self.headline()}"]
        if self.rhythm:
            r = self.rhythm
            lines.append(
                f"  tempo    {r.bpm.value:.2f} BPM ({r.bpm.confidence_label}, {r.bpm.method}), "
                f"{'constant' if r.is_constant_tempo else 'variable'}, "
                f"swing {r.swing_ratio:.3f}"
            )
        if self.tonal:
            t = self.tonal
            lines.append(
                f"  key      {t.key_name} / {t.camelot} "
                f"({t.key.confidence_label}), tuning {t.tuning_hz:.1f} Hz"
            )
            if t.chords:
                lines.append(f"  chords   {' '.join(t.chord_progression_labels(12))}")
        if self.structure and self.structure.form:
            lines.append(f"  form     {self.structure.form}")
        if self.stems:
            lines.append(
                "  stems    "
                + ", ".join(f"{k} {v.energy_share:.0%}" for k, v in self.stems.items())
            )
        if self.drums and self.drums.hits:
            lines.append(
                f"  groove   {self.drums.groove_name}, {len(self.drums.hits)} hits"
            )
        if self.genre:
            lines.append(
                "  genre    " + ", ".join(f"{n} {p:.0%}" for n, p in self.genre[:3])
            )
        for warning in self.warnings:
            lines.append(f"  ! {warning}")
        return lines


__all__ = [
    "CAMELOT",
    "DRUM_GM_NOTES",
    "PITCH_CLASSES",
    "SEGMENT_LABELS",
    "Chord",
    "Confidence",
    "DrumAnalysis",
    "DrumHit",
    "EffectGuess",
    "Estimate",
    "LyricLine",
    "LyricsAnalysis",
    "MelodicPart",
    "MixAnalysis",
    "Note",
    "RhythmAnalysis",
    "Segment",
    "SoundDesignGuess",
    "StemInfo",
    "StructureAnalysis",
    "TempoChange",
    "TimbreAnalysis",
    "TimeSignature",
    "TonalAnalysis",
    "TrackAnalysis",
    "asdict",
]
