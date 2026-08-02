"""The note highway — the Guitar-Hero-style learning view.

Given a recipe step, this produces a scrolling lane of notes that arrive at a
strike line in time with the music, plus the scoring that tells the learner
how they did. It is the piece that turns the analysis into practice.

The model here is purely data: positions, lanes, timing windows and hit
results. Drawing is the UI's job, and keeping them separate means the same
engine drives the Qt view, a future web view and the tests.

Design decisions that matter for playability:

* **Look-ahead is expressed in seconds, not pixels.** A note must appear the
  same distance ahead of the beat at 90 BPM and at 174 BPM, or the game feels
  wrong at one of them.
* **Timing windows are asymmetric-tolerant but symmetric in judgement.** Human
  players tend to hit early; the windows are centred anyway, because a
  practice tool that quietly rewards rushing teaches rushing.
* **Missed notes are scored, not skipped.** Silence is information: if the
  learner drops every hi-hat, the summary should say so.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from retrack.logging_setup import get_logger
from retrack.reverse.recipe import Step, StepEvent

log = get_logger(__name__)


class Judgement(str, Enum):
    PERFECT = "perfect"
    GOOD = "good"
    OK = "ok"
    MISS = "miss"
    EARLY = "early"
    LATE = "late"

    @property
    def points(self) -> int:
        return {"perfect": 100, "good": 70, "ok": 40}.get(self.value, 0)


@dataclass(slots=True)
class HighwayNote:
    """One note travelling down the highway."""

    id: int
    beat: float
    time: float  # seconds from the start of the step
    lane: int
    label: str
    duration: float = 0.25
    velocity: int = 100
    pitch: int | None = None
    kind: str = "note"
    #: Filled in when the player hits or misses it.
    judged: Judgement | None = None
    error_ms: float = 0.0

    @property
    def is_pending(self) -> bool:
        return self.judged is None

    def position(self, now: float, lookahead: float) -> float:
        """0 = at the strike line, 1 = at the top of the view.

        Values above 1 are not yet visible; below 0 have passed the line.
        """
        if lookahead <= 0:
            return 0.0
        return (self.time - now) / lookahead


@dataclass(slots=True)
class HitResult:
    note_id: int | None
    judgement: Judgement
    error_ms: float
    lane: int
    combo: int
    points: int


@dataclass(slots=True)
class SessionSummary:
    total_notes: int = 0
    hits: dict[str, int] = field(default_factory=dict)
    max_combo: int = 0
    score: int = 0
    #: Signed mean timing error, in ms. Negative means the player rushes.
    mean_error_ms: float = 0.0
    error_spread_ms: float = 0.0
    accuracy: float = 0.0
    #: Per-lane accuracy, so the UI can say "your hi-hats are the problem".
    lane_accuracy: dict[int, float] = field(default_factory=dict)

    @property
    def grade(self) -> str:
        if self.accuracy >= 0.97:
            return "S"
        if self.accuracy >= 0.92:
            return "A"
        if self.accuracy >= 0.83:
            return "B"
        if self.accuracy >= 0.70:
            return "C"
        if self.accuracy >= 0.50:
            return "D"
        return "F"

    def feedback(self) -> list[str]:
        """Specific, actionable notes rather than a bare score."""
        lines: list[str] = []
        if self.total_notes == 0:
            return ["Nothing was played."]

        lines.append(
            f"Grade {self.grade} — {self.accuracy:.0%} accuracy, {self.score} points, "
            f"best combo {self.max_combo}."
        )
        if abs(self.mean_error_ms) > 18:
            direction = "early" if self.mean_error_ms < 0 else "late"
            lines.append(
                f"You are consistently {abs(self.mean_error_ms):.0f} ms {direction}. "
                "That is a bias, not randomness — try counting the beat before the note "
                "rather than reacting to it."
            )
        elif self.error_spread_ms > 45:
            lines.append(
                f"Your timing scatters by {self.error_spread_ms:.0f} ms. Slow the tempo "
                "down until the spread tightens, then bring it back up."
            )
        else:
            lines.append("Your timing is steady. Try the next difficulty up.")

        if self.lane_accuracy:
            worst = min(self.lane_accuracy.items(), key=lambda item: item[1])
            if worst[1] < 0.7 and len(self.lane_accuracy) > 1:
                lines.append(
                    f"Lane {worst[0]} is your weakest at {worst[1]:.0%}. "
                    "Loop that part on its own."
                )
        misses = self.hits.get(Judgement.MISS.value, 0)
        if misses > self.total_notes * 0.25:
            lines.append(
                f"You missed {misses} notes entirely. Drop the playback rate to 75% and "
                "build back up."
            )
        return lines

    def to_dict(self) -> dict:
        return {
            "total_notes": self.total_notes,
            "hits": dict(self.hits),
            "max_combo": self.max_combo,
            "score": self.score,
            "accuracy": round(self.accuracy, 4),
            "grade": self.grade,
            "mean_error_ms": round(self.mean_error_ms, 2),
            "error_spread_ms": round(self.error_spread_ms, 2),
            "lane_accuracy": {k: round(v, 3) for k, v in self.lane_accuracy.items()},
            "feedback": self.feedback(),
        }


class Highway:
    """The playable state of one recipe step."""

    def __init__(
        self,
        step: Step,
        bpm: float,
        *,
        lanes: int = 5,
        lookahead_s: float = 3.0,
        window_perfect_ms: float = 35.0,
        window_good_ms: float = 70.0,
        window_ok_ms: float = 130.0,
        playback_rate: float = 1.0,
        loop_bars: int = 0,
        beats_per_bar: int = 4,
    ) -> None:
        self.step = step
        self.bpm = max(bpm, 1.0)
        self.lanes = max(2, lanes)
        self.lookahead_s = lookahead_s
        self.playback_rate = max(0.25, playback_rate)
        self.beats_per_bar = beats_per_bar

        # Windows scale with playback rate: at half speed a 35 ms window would
        # be twice as hard in musical terms, which is the opposite of what
        # slowing down is for.
        scale = 1.0 / self.playback_rate
        self.window_perfect = window_perfect_ms / 1000.0 * scale
        self.window_good = window_good_ms / 1000.0 * scale
        self.window_ok = window_ok_ms / 1000.0 * scale

        self.seconds_per_beat = 60.0 / self.bpm / self.playback_rate
        self.loop_length = (
            loop_bars * beats_per_bar * self.seconds_per_beat if loop_bars else 0.0
        )

        #: Lane index → label, after collapsing to the lanes actually used.
        self.lane_map: dict[int, str] = dict(step.lane_map)
        self.notes: list[HighwayNote] = self._build_notes(step.events)
        self.length = (
            self.loop_length
            or (max((n.time + n.duration for n in self.notes), default=0.0) + 1.0)
        )

        self.position = 0.0
        self.running = False
        self._started_at = 0.0
        self._offset = 0.0

        self.combo = 0
        self.max_combo = 0
        self.score = 0
        self.results: list[HitResult] = []

    # -- construction -------------------------------------------------------
    def _build_notes(self, events: list[StepEvent]) -> list[HighwayNote]:
        # Collapse to the lanes actually used, and narrow the highway to match.
        #
        # A step that teaches one instrument — "programme the kick" — assigns
        # every note to a single lane. Rendering that on a five-lane highway
        # leaves four empty columns and squeezes the notes into a fifth of the
        # width, which is both ugly and harder to read. Remapping keeps the
        # musical meaning (one lane per thing you hit) while using the space.
        used = sorted({int(e.lane) for e in events})
        if used:
            remap = {lane: index for index, lane in enumerate(used)}
            self.lanes = max(1, len(used))
            # The remapped labels live on the Highway, not on the Step. The
            # step is shared and a highway is rebuilt every time the lesson is
            # selected or restarted; mutating it would remap an already
            # remapped map and scramble the labels on the second attempt.
            self.lane_map = {
                remap[lane]: label
                for lane, label in self.step.lane_map.items()
                if lane in remap
            }
        else:
            remap = {}
            self.lane_map = dict(self.step.lane_map)

        notes: list[HighwayNote] = []
        for index, event in enumerate(sorted(events, key=lambda e: e.beat)):
            lane = remap.get(int(event.lane), 0)
            notes.append(
                HighwayNote(
                    id=index,
                    beat=event.beat,
                    time=event.beat * self.seconds_per_beat,
                    lane=int(np.clip(lane, 0, self.lanes - 1)),
                    label=event.label,
                    duration=max(event.duration * self.seconds_per_beat, 0.05),
                    velocity=event.velocity,
                    pitch=event.pitch,
                    kind=event.kind,
                )
            )
        return notes

    # -- transport ----------------------------------------------------------
    def start(self, *, count_in_bars: int = 1) -> None:
        self.running = True
        self._started_at = time.perf_counter()
        # Negative start time gives a count-in: notes are visible and
        # approaching before the first one is due.
        self._offset = -count_in_bars * self.beats_per_bar * self.seconds_per_beat
        self.position = self._offset

    def stop(self) -> None:
        self.running = False

    def reset(self) -> None:
        self.stop()
        self.position = 0.0
        self.combo = 0
        self.max_combo = 0
        self.score = 0
        self.results.clear()
        for note in self.notes:
            note.judged = None
            note.error_ms = 0.0

    def tick(self, now: float | None = None) -> float:
        """Advance the playhead. Returns the current position in seconds."""
        if not self.running:
            return self.position
        elapsed = (now or time.perf_counter()) - self._started_at
        self.position = self._offset + elapsed

        if self.loop_length and self.position >= self.loop_length:
            self._wrap()
        return self.position

    def _wrap(self) -> None:
        """Loop back, marking anything still unjudged as missed."""
        for note in self.notes:
            if note.is_pending and note.time < self.position:
                self._judge(note, Judgement.MISS, 0.0)
        self._started_at = time.perf_counter()
        self._offset = 0.0
        self.position = 0.0
        for note in self.notes:
            note.judged = None
            note.error_ms = 0.0

    # -- queries ------------------------------------------------------------
    def visible_notes(self, *, include_passed: float = 0.25) -> list[HighwayNote]:
        """Notes currently on screen, nearest the strike line first."""
        low = self.position - include_passed
        high = self.position + self.lookahead_s
        return [n for n in self.notes if low <= n.time <= high]

    def current_bar(self) -> int:
        bar_length = self.beats_per_bar * self.seconds_per_beat
        if bar_length <= 0:
            return 1
        return max(1, int(self.position // bar_length) + 1)

    def beat_phase(self) -> float:
        """Position within the current beat, 0-1. Drives the metronome pulse."""
        if self.seconds_per_beat <= 0:
            return 0.0
        return (self.position % self.seconds_per_beat) / self.seconds_per_beat

    def upcoming_label(self) -> str:
        """The next thing to play — shown as a hint above the highway."""
        for note in self.notes:
            if note.is_pending and note.time >= self.position:
                return note.label
        return ""

    # -- input --------------------------------------------------------------
    def hit(self, lane: int, at: float | None = None) -> HitResult:
        """Register a player input on *lane*."""
        moment = self.position if at is None else at

        candidates = [
            n for n in self.notes
            if n.lane == lane and n.is_pending and abs(n.time - moment) <= self.window_ok
        ]
        if not candidates:
            # A hit with no note nearby breaks the combo. Without this, mashing
            # every lane would score perfectly.
            self.combo = 0
            result = HitResult(None, Judgement.MISS, 0.0, lane, 0, 0)
            self.results.append(result)
            return result

        note = min(candidates, key=lambda n: abs(n.time - moment))
        error = moment - note.time
        magnitude = abs(error)

        if magnitude <= self.window_perfect:
            judgement = Judgement.PERFECT
        elif magnitude <= self.window_good:
            judgement = Judgement.GOOD
        else:
            judgement = Judgement.OK

        return self._judge(note, judgement, error * 1000.0)

    def _judge(self, note: HighwayNote, judgement: Judgement, error_ms: float) -> HitResult:
        note.judged = judgement
        note.error_ms = error_ms

        if judgement is Judgement.MISS:
            self.combo = 0
            points = 0
        else:
            self.combo += 1
            self.max_combo = max(self.max_combo, self.combo)
            # Combo multiplier caps at 4x, as in the games this borrows from:
            # it rewards consistency without making one long streak decide
            # the whole score.
            multiplier = min(4, 1 + self.combo // 10)
            points = judgement.points * multiplier
            self.score += points

        result = HitResult(note.id, judgement, error_ms, note.lane, self.combo, points)
        self.results.append(result)
        return result

    def expire_missed(self) -> list[HighwayNote]:
        """Mark notes that have passed the window as missed. Call each frame."""
        expired: list[HighwayNote] = []
        deadline = self.position - self.window_ok
        for note in self.notes:
            if note.is_pending and note.time < deadline:
                self._judge(note, Judgement.MISS, 0.0)
                expired.append(note)
        return expired

    # -- results ------------------------------------------------------------
    def summary(self) -> SessionSummary:
        judged = [n for n in self.notes if n.judged is not None]
        summary = SessionSummary(total_notes=len(self.notes), max_combo=self.max_combo,
                                 score=self.score)
        if not judged:
            return summary

        for note in judged:
            key = note.judged.value  # type: ignore[union-attr]
            summary.hits[key] = summary.hits.get(key, 0) + 1

        errors = [n.error_ms for n in judged if n.judged is not Judgement.MISS]
        if errors:
            summary.mean_error_ms = float(np.mean(errors))
            summary.error_spread_ms = float(np.std(errors))

        weighted = sum(
            {"perfect": 1.0, "good": 0.75, "ok": 0.4}.get(n.judged.value, 0.0)  # type: ignore[union-attr]
            for n in judged
        )
        summary.accuracy = float(weighted / max(len(self.notes), 1))

        by_lane: dict[int, list[float]] = {}
        for note in judged:
            score = {"perfect": 1.0, "good": 0.75, "ok": 0.4}.get(
                note.judged.value, 0.0  # type: ignore[union-attr]
            )
            by_lane.setdefault(note.lane, []).append(score)
        summary.lane_accuracy = {
            lane: float(np.mean(values)) for lane, values in by_lane.items()
        }
        return summary


def build_highway(
    step: Step,
    bpm: float,
    *,
    settings=None,
    beats_per_bar: int = 4,
    loop_bars: int = 0,
) -> Highway:
    """Construct a :class:`Highway` using the user's learn settings."""
    if settings is None:
        from retrack.config import get_settings

        settings = get_settings()
    learn = settings.learn
    return Highway(
        step,
        bpm,
        lanes=learn.lanes,
        lookahead_s=learn.lookahead_s,
        window_perfect_ms=learn.window_perfect_ms,
        window_good_ms=learn.window_good_ms,
        window_ok_ms=learn.window_ok_ms,
        playback_rate=learn.playback_rate,
        loop_bars=loop_bars or (step.bar_count if step.bar_count <= 4 else 0),
        beats_per_bar=beats_per_bar,
    )
