"""The reconstructed project model.

This is the "almost finished session" the program hands back: tracks, clips,
notes, automation, markers and device chains, on a real tempo grid. It is a
DAW project in every respect except that it was inferred from a rendered
audio file rather than saved by the DAW that made it.

The model is intentionally close to the common denominator of Ableton Live,
Bitwig, Reaper, FL Studio and the DAWproject open standard, so exporters can
be thin translations rather than re-derivations.

Times are stored in **beats**, not seconds. That is what makes the project
tempo-independent: change the BPM and everything still lines up, which is
exactly what you want when you are learning a track and want to slow it down.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from retrack.version import PROJECT_SCHEMA_VERSION


class TrackKind(str, Enum):
    AUDIO = "audio"
    MIDI = "midi"
    DRUM = "drum"
    GROUP = "group"
    RETURN = "return"
    MASTER = "master"


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Device:
    """One processor in a track's chain: an instrument or an effect."""

    name: str
    kind: str  # instrument | eq | compressor | reverb | delay | filter | saturation | limiter
    parameters: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    confidence: float = 0.5
    #: Where the guess came from, shown in the UI next to the device.
    evidence: str = ""
    #: Set when the user maps this to a real plugin they own.
    plugin_uid: str | None = None
    id: str = field(default_factory=_new_id)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "parameters": self.parameters,
            "enabled": self.enabled,
            "confidence": round(self.confidence, 3),
            "evidence": self.evidence,
            "plugin_uid": self.plugin_uid,
        }


# ---------------------------------------------------------------------------
# Automation
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AutomationPoint:
    beat: float
    value: float
    #: linear | hold | exponential
    curve: str = "linear"


@dataclass(slots=True)
class AutomationLane:
    """A parameter moving over time."""

    target: str  # e.g. "filter.cutoff", "volume", "send.reverb"
    points: list[AutomationPoint] = field(default_factory=list)
    unit: str = "normalized"  # normalized | hz | db | percent
    device_id: str | None = None
    confidence: float = 0.5

    def value_at(self, beat: float) -> float:
        """Interpolated value, clamped at the ends."""
        if not self.points:
            return 0.0
        if beat <= self.points[0].beat:
            return self.points[0].value
        if beat >= self.points[-1].beat:
            return self.points[-1].value
        for i in range(len(self.points) - 1):
            a, b = self.points[i], self.points[i + 1]
            if a.beat <= beat <= b.beat:
                if b.beat - a.beat < 1e-9 or a.curve == "hold":
                    return a.value
                t = (beat - a.beat) / (b.beat - a.beat)
                if a.curve == "exponential":
                    t = t * t
                return a.value + (b.value - a.value) * t
        return self.points[-1].value

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "unit": self.unit,
            "device_id": self.device_id,
            "confidence": round(self.confidence, 3),
            "points": [
                {"beat": round(p.beat, 5), "value": round(p.value, 5), "curve": p.curve}
                for p in self.points
            ],
        }


# ---------------------------------------------------------------------------
# Clips
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ClipNote:
    """A note inside a clip, positioned relative to the clip's start."""

    beat: float
    length: float
    pitch: int
    velocity: int = 90
    confidence: float = 0.5

    def to_dict(self) -> dict:
        return {
            "beat": round(self.beat, 5),
            "length": round(self.length, 5),
            "pitch": int(self.pitch),
            "velocity": int(self.velocity),
            "confidence": round(self.confidence, 3),
        }


@dataclass(slots=True)
class Clip:
    """A block of material on a track."""

    start: float  # in beats, from the project origin
    length: float  # in beats
    name: str = ""
    notes: list[ClipNote] = field(default_factory=list)
    #: For audio clips: path plus the offset into the file, in beats.
    audio_path: str | None = None
    audio_offset: float = 0.0
    loop: bool = False
    gain_db: float = 0.0
    #: Which analysis segment produced this clip, for the learn view.
    segment_label: str = ""
    colour: str = "#5a7fa8"
    id: str = field(default_factory=_new_id)

    @property
    def end(self) -> float:
        return self.start + self.length

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "start": round(self.start, 5),
            "length": round(self.length, 5),
            "loop": self.loop,
            "gain_db": round(self.gain_db, 2),
            "segment_label": self.segment_label,
            "colour": self.colour,
            "audio_path": self.audio_path,
            "audio_offset": round(self.audio_offset, 5),
            "notes": [n.to_dict() for n in self.notes],
        }


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Track:
    name: str
    kind: TrackKind = TrackKind.MIDI
    clips: list[Clip] = field(default_factory=list)
    devices: list[Device] = field(default_factory=list)
    automation: list[AutomationLane] = field(default_factory=list)
    volume_db: float = 0.0
    pan: float = 0.0  # -1 left, +1 right
    mute: bool = False
    solo: bool = False
    colour: str = "#5a7fa8"
    #: Name of the analysis stem this came from.
    source_stem: str | None = None
    #: For drum tracks: which drum class this lane holds.
    drum_kind: str | None = None
    #: Sends to return tracks, keyed by return-track name.
    sends: dict[str, float] = field(default_factory=dict)
    #: Free-form note explaining what this track is and how confident we are.
    annotation: str = ""
    confidence: float = 0.5
    id: str = field(default_factory=_new_id)

    @property
    def note_count(self) -> int:
        return sum(len(c.notes) for c in self.clips)

    @property
    def end_beat(self) -> float:
        return max((c.end for c in self.clips), default=0.0)

    def device_of(self, kind: str) -> Device | None:
        return next((d for d in self.devices if d.kind == kind), None)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind.value,
            "volume_db": round(self.volume_db, 2),
            "pan": round(self.pan, 3),
            "mute": self.mute,
            "solo": self.solo,
            "colour": self.colour,
            "source_stem": self.source_stem,
            "drum_kind": self.drum_kind,
            "sends": {k: round(v, 3) for k, v in self.sends.items()},
            "annotation": self.annotation,
            "confidence": round(self.confidence, 3),
            "clips": [c.to_dict() for c in self.clips],
            "devices": [d.to_dict() for d in self.devices],
            "automation": [a.to_dict() for a in self.automation],
        }


# ---------------------------------------------------------------------------
# Markers and scenes
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Marker:
    beat: float
    name: str
    kind: str = "section"  # section | cue | loop_in | loop_out | drop | mix_in | mix_out
    colour: str = "#c8a45a"

    def to_dict(self) -> dict:
        return {
            "beat": round(self.beat, 5),
            "name": self.name,
            "kind": self.kind,
            "colour": self.colour,
        }


# ---------------------------------------------------------------------------
# Project
# ---------------------------------------------------------------------------

#: A stable colour per role, so the arrangement reads at a glance and matches
#: what DAW users already expect.
ROLE_COLOURS = {
    "drums": "#e06c5a",
    "kick": "#e0503a",
    "snare": "#e08a5a",
    "clap": "#e0a05a",
    "closed_hat": "#d8c05a",
    "open_hat": "#c8d05a",
    "ride": "#a8d06a",
    "crash": "#88d07a",
    "perc": "#b0c060",
    "bass": "#5a9de0",
    "sub": "#4a7fd0",
    "other": "#9d7ae0",
    "chords": "#8a6ad8",
    "lead": "#e05aa8",
    "pad": "#6ad0c0",
    "arpeggio": "#c05ad0",
    "vocals": "#f0d05a",
    "piano": "#7ac0e0",
    "guitar": "#d08a5a",
    "fx": "#909090",
    "master": "#c0c0c0",
}


@dataclass(slots=True)
class Project:
    """A reconstructed session."""

    name: str
    bpm: float = 120.0
    time_signature: tuple[int, int] = (4, 4)
    key_root: int = 0
    key_mode: str = "major"
    tracks: list[Track] = field(default_factory=list)
    markers: list[Marker] = field(default_factory=list)
    master: Track = field(
        default_factory=lambda: Track(name="Master", kind=TrackKind.MASTER, colour="#c0c0c0")
    )
    returns: list[Track] = field(default_factory=list)
    #: Seconds of the source audio that beat 0 corresponds to.
    grid_offset_s: float = 0.0
    length_beats: float = 0.0
    source_audio: str | None = None
    schema_version: int = PROJECT_SCHEMA_VERSION
    #: Overall confidence in the reconstruction, 0-1.
    confidence: float = 0.5
    notes: list[str] = field(default_factory=list)

    # -- conversions --------------------------------------------------------
    @property
    def beats_per_bar(self) -> int:
        return self.time_signature[0]

    @property
    def length_bars(self) -> float:
        return self.length_beats / max(self.beats_per_bar, 1)

    def beats_to_seconds(self, beats: float) -> float:
        return self.grid_offset_s + beats * 60.0 / max(self.bpm, 1e-6)

    def seconds_to_beats(self, seconds: float) -> float:
        return (seconds - self.grid_offset_s) * max(self.bpm, 1e-6) / 60.0

    def bar_to_beats(self, bar: int) -> float:
        return (bar - 1) * self.beats_per_bar

    # -- queries ------------------------------------------------------------
    def track_by_name(self, name: str) -> Track | None:
        return next((t for t in self.tracks if t.name == name), None)

    def tracks_of(self, kind: TrackKind) -> list[Track]:
        return [t for t in self.tracks if t.kind == kind]

    @property
    def all_tracks(self) -> list[Track]:
        return [*self.tracks, *self.returns, self.master]

    def markers_of(self, kind: str) -> list[Marker]:
        return [m for m in self.markers if m.kind == kind]

    def clips_at(self, beat: float) -> list[tuple[Track, Clip]]:
        return [
            (track, clip)
            for track in self.tracks
            for clip in track.clips
            if clip.start <= beat < clip.end
        ]

    def statistics(self) -> dict[str, Any]:
        return {
            "tracks": len(self.tracks),
            "midi_tracks": len([t for t in self.tracks if t.kind == TrackKind.MIDI]),
            "drum_tracks": len([t for t in self.tracks if t.kind == TrackKind.DRUM]),
            "audio_tracks": len([t for t in self.tracks if t.kind == TrackKind.AUDIO]),
            "clips": sum(len(t.clips) for t in self.tracks),
            "notes": sum(t.note_count for t in self.tracks),
            "devices": sum(len(t.devices) for t in self.all_tracks),
            "automation_lanes": sum(len(t.automation) for t in self.all_tracks),
            "markers": len(self.markers),
            "length_bars": round(self.length_bars, 1),
        }

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "bpm": round(self.bpm, 4),
            "time_signature": list(self.time_signature),
            "key_root": self.key_root,
            "key_mode": self.key_mode,
            "grid_offset_s": round(self.grid_offset_s, 5),
            "length_beats": round(self.length_beats, 3),
            "source_audio": self.source_audio,
            "confidence": round(self.confidence, 3),
            "notes": list(self.notes),
            "statistics": self.statistics(),
            "tracks": [t.to_dict() for t in self.tracks],
            "returns": [t.to_dict() for t in self.returns],
            "master": self.master.to_dict(),
            "markers": [m.to_dict() for m in self.markers],
        }

    # -- construction helpers ----------------------------------------------
    def add_track(self, track: Track) -> Track:
        if track.colour == "#5a7fa8":
            key = track.drum_kind or track.source_stem or track.name.lower()
            track.colour = ROLE_COLOURS.get(key, "#5a7fa8")
        self.tracks.append(track)
        return track

    def add_marker(self, beat: float, name: str, kind: str = "section") -> Marker:
        marker = Marker(beat=beat, name=name, kind=kind)
        self.markers.append(marker)
        return marker

    def summary_lines(self) -> list[str]:
        from retrack.analysis.features import PITCH_CLASSES

        stats = self.statistics()
        lines = [
            f"{self.name}",
            f"  {self.bpm:.2f} BPM  {self.time_signature[0]}/{self.time_signature[1]}  "
            f"{PITCH_CLASSES[self.key_root % 12]} {self.key_mode}  "
            f"{stats['length_bars']:.0f} bars",
            f"  {stats['tracks']} tracks, {stats['clips']} clips, {stats['notes']} notes, "
            f"{stats['devices']} devices, {stats['automation_lanes']} automation lanes",
        ]
        for track in self.tracks:
            detail = f"{track.note_count} notes" if track.note_count else f"{len(track.clips)} clips"
            devices = ", ".join(d.name for d in track.devices) or "no devices"
            lines.append(f"    {track.name:<22} {track.kind.value:<6} {detail:<14} [{devices}]")
        if self.master.devices:
            lines.append(
                "    " + f"{'Master':<22} chain: "
                + " -> ".join(d.name for d in self.master.devices)
            )
        return lines
