"""The build recipe: how to make this track, one step at a time.

This is the piece that turns RETRACK from an analyser into a teacher. A
producer who forgot how they made something, or a beginner trying to learn,
does not want a JSON dump — they want "start here, then add this, then do
that", in the order the track was probably built, with the reason for each
step.

The ordering is not the order things appear in the arrangement. It is the
order a producer actually works: set the tempo, get the drums going, add the
bass, build the harmony, then the arrangement, then the mix. That ordering is
what makes the lesson feel like a lesson.

Each :class:`Step` carries everything the learn view needs: a title, an
explanation, the target track, the bar range it applies to, and the concrete
events (notes or hits) the user has to play — which is what the Guitar Hero
highway renders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from retrack.analysis.features import PITCH_CLASSES, TrackAnalysis
from retrack.logging_setup import get_logger
from retrack.reverse.model import Project, Track, TrackKind

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class StepEvent:
    """One thing the learner has to do at a moment in time.

    ``lane`` is the highway column. ``label`` is what is printed on the note —
    a drum name, a note name, or a control name.
    """

    beat: float
    lane: int
    label: str
    duration: float = 0.25
    velocity: int = 100
    pitch: int | None = None
    kind: str = "note"  # note | hit | control | automation


@dataclass(slots=True)
class Step:
    index: int
    title: str
    category: str  # setup | drums | bass | harmony | melody | arrangement | mix | master
    explanation: str
    #: Practical instructions, one per line.
    instructions: list[str] = field(default_factory=list)
    track_name: str | None = None
    start_bar: int = 1
    end_bar: int = 1
    events: list[StepEvent] = field(default_factory=list)
    #: Highway lane assignment: ``lane -> label``.
    lane_map: dict[int, str] = field(default_factory=dict)
    difficulty: str = "beginner"  # beginner | intermediate | pro
    estimated_minutes: int = 5
    #: Concepts this step teaches, for the glossary links in the UI.
    concepts: list[str] = field(default_factory=list)
    confidence: float = 0.5

    @property
    def bar_count(self) -> int:
        return max(1, self.end_bar - self.start_bar + 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "title": self.title,
            "category": self.category,
            "explanation": self.explanation,
            "instructions": list(self.instructions),
            "track_name": self.track_name,
            "start_bar": self.start_bar,
            "end_bar": self.end_bar,
            "bar_count": self.bar_count,
            "difficulty": self.difficulty,
            "estimated_minutes": self.estimated_minutes,
            "concepts": list(self.concepts),
            "confidence": round(self.confidence, 3),
            "lane_map": {str(k): v for k, v in self.lane_map.items()},
            "event_count": len(self.events),
            "events": [
                {
                    "beat": round(e.beat, 4),
                    "lane": e.lane,
                    "label": e.label,
                    "duration": round(e.duration, 4),
                    "velocity": e.velocity,
                    "pitch": e.pitch,
                    "kind": e.kind,
                }
                for e in self.events
            ],
        }


@dataclass(slots=True)
class Recipe:
    project_name: str
    bpm: float
    key: str
    steps: list[Step] = field(default_factory=list)
    #: Total estimated time to rebuild the track.
    total_minutes: int = 0
    summary: str = ""

    def steps_of(self, category: str) -> list[Step]:
        return [s for s in self.steps if s.category == category]

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "bpm": round(self.bpm, 3),
            "key": self.key,
            "total_minutes": self.total_minutes,
            "summary": self.summary,
            "step_count": len(self.steps),
            "steps": [s.to_dict() for s in self.steps],
        }

    def as_text(self) -> str:
        lines = [
            f"HOW TO BUILD: {self.project_name}",
            f"{self.bpm:.1f} BPM  |  {self.key}  |  {len(self.steps)} steps  "
            f"|  about {self.total_minutes} minutes",
            "",
            self.summary,
            "",
        ]
        for step in self.steps:
            lines.append(f"--- Step {step.index}: {step.title} ---")
            lines.append(f"    [{step.category}] bars {step.start_bar}-{step.end_bar}")
            lines.append(f"    {step.explanation}")
            for instruction in step.instructions:
                lines.append(f"      - {instruction}")
            lines.append("")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Lane assignment
# ---------------------------------------------------------------------------

#: Drum classes in the order they get highway lanes. Chosen so the most
#: frequent instruments land on the outer lanes, which are easiest to hit —
#: the same reasoning rhythm games use.
_DRUM_LANE_ORDER = (
    "kick", "snare", "clap", "closed_hat", "open_hat",
    "ride", "crash", "low_tom", "mid_tom", "high_tom", "rimshot", "shaker", "perc",
)


def _assign_drum_lanes(kinds: list[str], lanes: int) -> dict[str, int]:
    """Map drum classes to highway lanes."""
    ordered = [k for k in _DRUM_LANE_ORDER if k in kinds]
    ordered += [k for k in kinds if k not in ordered]
    return {kind: index % lanes for index, kind in enumerate(ordered)}


def _assign_pitch_lanes(pitches: list[int], lanes: int) -> dict[int, int]:
    """Map MIDI pitches to lanes, low to high across the highway.

    Using scale position rather than raw pitch keeps a melody on a small
    number of lanes even when it spans two octaves, which is what makes it
    readable at speed.
    """
    if not pitches:
        return {}
    unique = sorted(set(pitches))
    if len(unique) <= lanes:
        return {pitch: index for index, pitch in enumerate(unique)}
    low, high = min(unique), max(unique)
    span = max(high - low, 1)
    return {
        pitch: int(np.clip((pitch - low) / span * (lanes - 1), 0, lanes - 1))
        for pitch in unique
    }


# ---------------------------------------------------------------------------
# Step builders
# ---------------------------------------------------------------------------


def _setup_step(analysis: TrackAnalysis, project: Project) -> Step:
    rhythm = analysis.rhythm
    signature = f"{project.time_signature[0]}/{project.time_signature[1]}"
    key = f"{PITCH_CLASSES[project.key_root % 12]} {project.key_mode}"
    camelot = analysis.camelot

    instructions = [
        f"Set the project tempo to {project.bpm:.2f} BPM.",
        f"Set the time signature to {signature}.",
        f"Work in {key} (Camelot {camelot}) — that is the key this track sits in.",
    ]
    if rhythm and rhythm.swing_ratio > 0.52:
        instructions.append(
            f"Set the global swing/shuffle to about "
            f"{(rhythm.swing_ratio - 0.5) * 200:.0f}% — this track is swung, and "
            "programming it straight will not feel right."
        )
    else:
        instructions.append("Leave swing off; this track is straight.")
    if analysis.tonal and abs(analysis.tonal.tuning_cents_offset) > 8:
        instructions.append(
            f"Note: the source is tuned {analysis.tonal.tuning_cents_offset:+.0f} cents from "
            f"A440 (reference ≈ {analysis.tonal.tuning_hz:.1f} Hz). Match it if you want to "
            "layer against the original."
        )

    return Step(
        index=1,
        title="Set up the session",
        category="setup",
        explanation=(
            "Everything downstream depends on these three numbers. Get the tempo, the "
            "meter and the key right first and the rest of the track will line up on "
            "its own; get them wrong and every part you write afterwards will need "
            "redoing."
        ),
        instructions=instructions,
        start_bar=1,
        end_bar=int(project.length_bars) or 1,
        estimated_minutes=2,
        concepts=["tempo", "time signature", "key", "Camelot wheel", "swing"],
        confidence=rhythm.bpm.confidence if rhythm else 0.5,
    )


def _drum_steps(
    analysis: TrackAnalysis, project: Project, lanes: int, start_index: int
) -> list[Step]:
    if not analysis.drums or not analysis.drums.patterns:
        return []

    drums = analysis.drums
    steps: list[Step] = []
    index = start_index
    beats_per_bar = project.beats_per_bar
    step_beats = beats_per_bar / drums.steps_per_bar

    # Teach the kit in order of importance, one instrument at a time. Layering
    # instruments one by one is how the pattern is actually built, and it is
    # the only way a beginner can follow along at tempo.
    ordered = sorted(
        drums.patterns.items(),
        key=lambda kv: (
            _DRUM_LANE_ORDER.index(kv[0]) if kv[0] in _DRUM_LANE_ORDER else 99
        ),
    )
    lane_map = _assign_drum_lanes([k for k, _ in ordered], lanes)

    for kind, pattern in ordered:
        active = [i for i, v in enumerate(pattern) if v > 0.05]
        if not active:
            continue

        hits = drums.hits_of(kind)
        humanisation = drums.humanisation_ms.get(kind, 0.0)
        lane = lane_map.get(kind, 0)

        events = [
            StepEvent(
                beat=step * step_beats,
                lane=lane,
                label=kind.replace("_", " "),
                duration=step_beats * 0.8,
                velocity=int(np.clip(pattern[step] * 127, 20, 127)),
                kind="hit",
            )
            for step in active
        ]

        positions = ", ".join(_step_name(s, drums.steps_per_bar) for s in active)
        instructions = [
            f"Place {kind.replace('_', ' ')} hits on: {positions}.",
            f"Velocity varies between {min(pattern[s] for s in active):.2f} and "
            f"{max(pattern[s] for s in active):.2f} — keep some dynamics, do not make "
            "every hit identical.",
        ]
        if humanisation > 10:
            instructions.append(
                f"These are played roughly {humanisation:.0f} ms off the grid on average. "
                "Turn quantise down or nudge them by hand for the same feel."
            )
        else:
            instructions.append("These sit on the grid — quantise fully.")

        steps.append(
            Step(
                index=index,
                title=f"Programme the {kind.replace('_', ' ')}",
                category="drums",
                explanation=_drum_explanation(kind, active, drums.steps_per_bar),
                instructions=instructions,
                track_name=kind.replace("_", " ").title(),
                start_bar=1,
                end_bar=1,
                events=events,
                lane_map={lane: kind.replace("_", " ")},
                difficulty="beginner" if kind in ("kick", "snare", "clap") else "intermediate",
                estimated_minutes=3,
                concepts=["step sequencing", "velocity", "quantisation", kind],
                confidence=float(np.mean([h.confidence for h in hits])) if hits else 0.4,
            )
        )
        index += 1

    # A combined step so the learner plays the whole kit together.
    if len(steps) > 1:
        all_events: list[StepEvent] = []
        for step in steps:
            all_events.extend(step.events)
        all_events.sort(key=lambda e: e.beat)
        steps.append(
            Step(
                index=index,
                title="Play the full groove",
                category="drums",
                explanation=(
                    f"Now all the parts together. The result is a "
                    f"{drums.groove_name} pattern — this is the rhythmic identity of "
                    "the track, and everything else is written around it."
                ),
                instructions=[
                    "Loop one bar and play the whole kit until it is comfortable.",
                    "Listen for which instrument carries the pulse and which fills the gaps.",
                ],
                start_bar=1,
                end_bar=1,
                events=all_events,
                lane_map={v: k.replace("_", " ") for k, v in lane_map.items()},
                difficulty="intermediate",
                estimated_minutes=5,
                concepts=["groove", drums.groove_name],
                confidence=drums.groove_confidence,
            )
        )
    return steps


def _step_name(step: int, steps_per_bar: int) -> str:
    """Musician-readable step name: "1", "1e", "1&", "1a" for 16ths."""
    per_beat = max(1, steps_per_bar // 4)
    beat = step // per_beat + 1
    sub = step % per_beat
    if per_beat == 4:
        return f"{beat}{['', 'e', '&', 'a'][sub]}"
    if per_beat == 2:
        return f"{beat}{['', '&'][sub]}"
    return str(beat)


def _drum_explanation(kind: str, active: list[int], steps_per_bar: int) -> str:
    per_beat = max(1, steps_per_bar // 4)
    on_beats = [s for s in active if s % per_beat == 0]

    if kind == "kick":
        if len(on_beats) >= 4:
            return (
                "A kick on every beat. This is the four-on-the-floor pulse that defines "
                "house and techno — it is the metronome the dancefloor moves to, and "
                "everything else is placed relative to it."
            )
        return (
            "The kick is syncopated rather than on every beat. That leaves space between "
            "hits, which is what gives the groove its bounce."
        )
    if kind in ("snare", "clap"):
        return (
            f"The {kind} lands on beats 2 and 4 — the backbeat. It answers the kick and "
            "is what makes people nod their heads."
        )
    if "hat" in kind:
        return (
            "Hi-hats fill the space between the kick and snare. Their placement and "
            "velocity carry most of the groove's feel; small changes here change the "
            "whole character."
        )
    return f"The {kind.replace('_', ' ')} adds detail and movement on top of the core pattern."


def _bass_and_melody_steps(
    analysis: TrackAnalysis, project: Project, lanes: int, start_index: int
) -> list[Step]:
    steps: list[Step] = []
    index = start_index

    # Bass first: it is written against the kick and defines the harmony's root.
    order = sorted(
        project.tracks_of(TrackKind.MIDI),
        key=lambda t: 0 if (t.source_stem == "bass" or "bass" in t.name.lower()) else 1,
    )

    for track in order:
        if not track.clips:
            continue
        clip = max(track.clips, key=lambda c: len(c.notes))
        if not clip.notes:
            continue

        pitches = [n.pitch for n in clip.notes]
        pitch_lanes = _assign_pitch_lanes(pitches, lanes)

        # Cap what is shown: a highway with 400 notes on it teaches nothing.
        notes = sorted(clip.notes, key=lambda n: n.beat)[:96]
        events = [
            StepEvent(
                beat=n.beat,
                lane=pitch_lanes.get(n.pitch, 0),
                label=_note_name(n.pitch),
                duration=n.length,
                velocity=n.velocity,
                pitch=n.pitch,
                kind="note",
            )
            for n in notes
        ]

        is_bass = track.source_stem == "bass" or "bass" in track.name.lower()
        category = "bass" if is_bass else "melody"

        instructions = [
            f"Draw {len(clip.notes)} notes over {clip.length / project.beats_per_bar:.0f} bars.",
            f"Range: {_note_name(min(pitches))} to {_note_name(max(pitches))}.",
        ]
        design = next(
            (s for s in analysis.sound_design if s.stem == track.source_stem), None
        )
        if design:
            instructions.append(f"Sound: {design.synthesis_type}.")
            instructions.extend(design.recipe.split("\n"))
        if is_bass:
            instructions.append(
                "Keep the bass mono and high-pass everything else below about 120 Hz so "
                "they do not fight."
            )
        sidechain = next(
            (
                s
                for s in (analysis.mix.sidechain if analysis.mix else [])
                if s.get("target") == track.source_stem
            ),
            None,
        )
        if sidechain:
            instructions.append(
                f"Sidechain this to the kick: about {sidechain['depth_db']:.0f} dB of "
                f"ducking, recovering over {sidechain['release_ms']:.0f} ms. This is the "
                "pumping you hear."
            )

        steps.append(
            Step(
                index=index,
                title=f"Write the {track.name.lower()}",
                category=category,
                explanation=_part_explanation(track, is_bass),
                instructions=instructions,
                track_name=track.name,
                start_bar=int(clip.start / project.beats_per_bar) + 1,
                end_bar=int(clip.end / project.beats_per_bar),
                events=events,
                lane_map={
                    lane: _note_name(pitch)
                    for pitch, lane in sorted(pitch_lanes.items(), key=lambda kv: kv[1])
                },
                difficulty="beginner" if is_bass else "intermediate",
                estimated_minutes=8,
                concepts=(
                    ["bassline", "sidechain", "mono bass"]
                    if is_bass
                    else ["melody", "synthesis", "arrangement"]
                ),
                confidence=track.confidence,
            )
        )
        index += 1
    return steps


def _note_name(pitch: int) -> str:
    return f"{PITCH_CLASSES[pitch % 12]}{pitch // 12 - 1}"


def _part_explanation(track: Track, is_bass: bool) -> str:
    if is_bass:
        return (
            "The bass is written against the kick, not against the melody. Where the "
            "kick hits, the bass usually gets out of the way — either by not playing or "
            "by being ducked — and that interlock is most of what makes a dance track "
            "feel tight."
        )
    return (
        f"This is the {track.name.lower()} part. Note where it enters and leaves: parts "
        "coming in and dropping out is how an arrangement creates movement without "
        "anything actually changing."
    )


def _harmony_step(analysis: TrackAnalysis, project: Project, index: int) -> Step | None:
    if not analysis.tonal or not analysis.tonal.chords:
        return None

    tonal = analysis.tonal
    # The repeating core progression, not every chord in the track.
    labels = [c.label for c in tonal.chords]
    numerals = tonal.roman_numerals()
    loop_length = _detect_progression_loop(labels)
    core = labels[:loop_length]
    core_numerals = numerals[:loop_length]

    return Step(
        index=index,
        title="Lay out the chord progression",
        category="harmony",
        explanation=(
            f"The whole track runs on a {loop_length}-chord loop: "
            f"{' - '.join(core)}. In roman numerals that is "
            f"{' - '.join(core_numerals)} in {tonal.key_name}. Learning the numerals "
            "rather than the letters means you can move this progression to any key."
        ),
        instructions=[
            f"Loop: {' | '.join(core)}",
            f"Function: {' | '.join(core_numerals)}",
            f"One chord per bar at {project.bpm:.0f} BPM.",
            f"Scale to write over: {tonal.key_name} ({tonal.mode_name}).",
            f"For harmonic mixing, this sits at Camelot {tonal.camelot} — compatible with "
            f"{', '.join(tonal.compatible_camelot()[1:])}.",
        ],
        start_bar=1,
        end_bar=loop_length,
        difficulty="intermediate",
        estimated_minutes=6,
        concepts=["chord progression", "roman numerals", "diatonic harmony", "Camelot"],
        confidence=tonal.key.confidence,
    )


def _detect_progression_loop(labels: list[str], max_length: int = 8) -> int:
    """Length of the repeating chord cycle."""
    if len(labels) < 4:
        return len(labels)
    for length in range(2, min(max_length, len(labels) // 2) + 1):
        candidate = labels[:length]
        repeats = len(labels) // length
        if repeats < 2:
            continue
        if all(
            labels[i * length : (i + 1) * length] == candidate for i in range(min(repeats, 4))
        ):
            return length
    return min(4, len(labels))


def _arrangement_step(analysis: TrackAnalysis, project: Project, index: int) -> Step | None:
    if not analysis.structure or not analysis.structure.segments:
        return None

    structure = analysis.structure
    instructions = []
    for segment in structure.segments:
        stems = ", ".join(segment.active_stems) if segment.active_stems else "—"
        instructions.append(
            f"Bars {segment.start_bar}-{segment.start_bar + max(segment.bar_length, 1) - 1}: "
            f"{segment.label} ({segment.bar_length} bars), energy "
            f"{segment.energy:.0%}, playing: {stems}"
        )

    events = [
        StepEvent(
            beat=project.seconds_to_beats(segment.start),
            lane=i % 5,
            label=segment.label,
            duration=project.seconds_to_beats(segment.end)
            - project.seconds_to_beats(segment.start),
            kind="control",
        )
        for i, segment in enumerate(structure.segments)
    ]

    return Step(
        index=index,
        title="Build the arrangement",
        category="arrangement",
        explanation=(
            f"The form is: {structure.form}. Notice that the sections are almost all "
            "powers of two — 4, 8 or 16 bars. That regularity is not decoration; it is "
            "what lets a DJ mix the track, and breaking it is the fastest way to make "
            "something unmixable."
        ),
        instructions=instructions,
        start_bar=1,
        end_bar=int(project.length_bars) or 1,
        events=events,
        lane_map={i: s.label for i, s in enumerate(structure.segments[:5])},
        difficulty="intermediate",
        estimated_minutes=15,
        concepts=["arrangement", "phrasing", "8-bar phrases", "energy curve"],
        confidence=0.6,
    )


def _mix_steps(analysis: TrackAnalysis, project: Project, start_index: int) -> list[Step]:
    steps: list[Step] = []
    index = start_index

    if analysis.mix and analysis.mix.sidechain:
        link = analysis.mix.sidechain[0]
        steps.append(
            Step(
                index=index,
                title="Set up the sidechain",
                category="mix",
                explanation=(
                    "Sidechain compression ducks one sound whenever another plays. Here "
                    f"the {link['source']} ducks the {link['target']} by about "
                    f"{link['depth_db']:.0f} dB. It does two jobs at once: it stops the "
                    "kick and bass fighting for the same space, and it creates the "
                    "pumping motion that carries the groove."
                ),
                instructions=[
                    f"Put a compressor on the {link['target']} and key it from the "
                    f"{link['source']}.",
                    f"Depth: about {link['depth_db']:.0f} dB of gain reduction.",
                    f"Release: about {link['release_ms']:.0f} ms — this is the parameter "
                    "that sets how the pump feels. Too short and it clicks, too long and "
                    "the bass never comes back.",
                    "Attack: as fast as the compressor allows.",
                ],
                start_bar=1,
                end_bar=int(project.length_bars) or 1,
                difficulty="intermediate",
                estimated_minutes=6,
                concepts=["sidechain compression", "ducking", "frequency masking"],
                confidence=link.get("confidence", 0.5),
            )
        )
        index += 1

    if analysis.mix:
        instructions = []
        loudness = analysis.mix.loudness or {}
        if loudness:
            instructions.append(
                f"Target around {loudness.get('integrated_lufs', -10):.1f} LUFS integrated "
                f"with {loudness.get('loudness_range_lu', 5):.1f} LU of range."
            )
            instructions.append(
                f"Keep true peak at or below {loudness.get('true_peak_dbtp', -1):.1f} dBTP."
            )
        for device in analysis.mix.master_chain:
            instructions.append(f"{device.name}: {device.evidence}")
        if analysis.mix.width_per_band:
            low = analysis.mix.width_per_band.get("bass", 0.0)
            if low < 0.12:
                instructions.append(
                    "The low end is mono. Do the same — it keeps the bass solid on a big "
                    "system and stops phase problems."
                )

        steps.append(
            Step(
                index=index,
                title="Mix and master",
                category="master",
                explanation=(
                    "The mastering stage is where the track gets its final loudness and "
                    "polish. The numbers below are measured from the original, so they "
                    "tell you what target it was actually mastered to — which is more "
                    "useful than any generic guideline."
                ),
                instructions=instructions,
                start_bar=1,
                end_bar=int(project.length_bars) or 1,
                difficulty="pro",
                estimated_minutes=20,
                concepts=["LUFS", "true peak", "loudness range", "limiting", "stereo width"],
                confidence=0.7,
            )
        )
        index += 1

    return steps


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def build_recipe(
    analysis: TrackAnalysis,
    project: Project,
    *,
    lanes: int = 5,
    difficulty: str = "beginner",
) -> Recipe:
    """Generate the ordered, teachable build recipe."""
    key = f"{PITCH_CLASSES[project.key_root % 12]} {project.key_mode}"
    recipe = Recipe(project_name=project.name, bpm=project.bpm, key=key)

    steps: list[Step] = [_setup_step(analysis, project)]
    steps.extend(_drum_steps(analysis, project, lanes, len(steps) + 1))

    harmony = _harmony_step(analysis, project, len(steps) + 1)
    if harmony:
        steps.append(harmony)

    steps.extend(_bass_and_melody_steps(analysis, project, lanes, len(steps) + 1))

    arrangement = _arrangement_step(analysis, project, len(steps) + 1)
    if arrangement:
        steps.append(arrangement)

    steps.extend(_mix_steps(analysis, project, len(steps) + 1))

    # Filter by difficulty, then renumber so the user sees 1..N with no gaps.
    order = {"beginner": 0, "intermediate": 1, "pro": 2}
    ceiling = order.get(difficulty, 0)
    if difficulty != "pro":
        steps = [s for s in steps if order.get(s.difficulty, 0) <= ceiling + 1]
    for position, step in enumerate(steps, start=1):
        step.index = position

    recipe.steps = steps
    recipe.total_minutes = sum(s.estimated_minutes for s in steps)
    recipe.summary = (
        f"{len(steps)} steps to rebuild this track from scratch: "
        f"{len(recipe.steps_of('drums'))} on drums, "
        f"{len(recipe.steps_of('bass')) + len(recipe.steps_of('melody'))} on melodic parts, "
        f"then arrangement and mixing. Work through them in order — each step assumes "
        f"the previous one is done."
    )

    log.info("recipe: %d steps, ~%d minutes", len(steps), recipe.total_minutes)
    return recipe
