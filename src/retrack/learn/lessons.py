"""Lesson planning: turning a recipe into a course.

A recipe says how the track was built. A lesson plan says in what order to
*learn* it, at what tempo, with what to practise when a section is failed —
which is a different ordering. You do not teach someone the master-bus chain
before they can play the kick.

Progression rules encoded here:

* **Tempo ramps.** A part is introduced below performance tempo and stepped up
  as accuracy allows. This is standard practice-room method and it is the
  single most effective thing a practice tool can automate.
* **Mastery gates.** A lesson unlocks the next one at 80% accuracy, so the
  learner cannot outrun their own foundation.
* **Targeted remediation.** A failed lesson produces a drill on the specific
  lane or bar range that went wrong, not a repeat of the whole thing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from retrack.logging_setup import get_logger
from retrack.reverse.recipe import Recipe, Step

log = get_logger(__name__)

#: Accuracy needed to unlock the next lesson.
MASTERY_THRESHOLD = 0.80
#: Accuracy needed to move up a tempo step.
TEMPO_UP_THRESHOLD = 0.90


@dataclass(slots=True)
class Lesson:
    """One practisable unit."""

    index: int
    step: Step
    title: str
    #: Playback rates to work through, slowest first.
    tempo_ladder: list[float] = field(default_factory=lambda: [0.75, 0.9, 1.0])
    #: How many bars to loop. 0 means the whole step.
    loop_bars: int = 1
    prerequisite: int | None = None
    #: Best accuracy achieved, 0-1.
    best_accuracy: float = 0.0
    #: Highest rate cleared at TEMPO_UP_THRESHOLD.
    cleared_rate: float = 0.0
    attempts: int = 0

    @property
    def mastered(self) -> bool:
        return self.best_accuracy >= MASTERY_THRESHOLD and self.cleared_rate >= 1.0

    @property
    def next_rate(self) -> float:
        """The rate to practise at now."""
        for rate in self.tempo_ladder:
            if rate > self.cleared_rate:
                return rate
        return self.tempo_ladder[-1]

    def record(self, accuracy: float, rate: float) -> str:
        """Log an attempt. Returns a short message for the UI."""
        self.attempts += 1
        self.best_accuracy = max(self.best_accuracy, accuracy)

        if accuracy >= TEMPO_UP_THRESHOLD and rate >= self.next_rate - 1e-6:
            self.cleared_rate = max(self.cleared_rate, rate)
            if self.cleared_rate >= 1.0:
                return "Cleared at full tempo. Move on to the next lesson."
            return (
                f"Cleared at {rate:.0%}. Stepping up to {self.next_rate:.0%}."
            )
        if accuracy >= MASTERY_THRESHOLD:
            return f"{accuracy:.0%} — solid. Run it once more to clear this tempo."
        if accuracy >= 0.6:
            return f"{accuracy:.0%} — close. Same tempo again."
        return f"{accuracy:.0%} — drop the tempo and rebuild it."

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "title": self.title,
            "step_index": self.step.index,
            "category": self.step.category,
            "tempo_ladder": self.tempo_ladder,
            "loop_bars": self.loop_bars,
            "prerequisite": self.prerequisite,
            "best_accuracy": round(self.best_accuracy, 4),
            "cleared_rate": self.cleared_rate,
            "attempts": self.attempts,
            "mastered": self.mastered,
        }


@dataclass(slots=True)
class LessonPlan:
    track_name: str
    bpm: float
    lessons: list[Lesson] = field(default_factory=list)

    @property
    def progress(self) -> float:
        if not self.lessons:
            return 0.0
        return sum(1 for lesson in self.lessons if lesson.mastered) / len(self.lessons)

    def available(self) -> list[Lesson]:
        """Lessons whose prerequisite is met."""
        mastered = {lesson.index for lesson in self.lessons if lesson.mastered}
        return [
            lesson
            for lesson in self.lessons
            if lesson.prerequisite is None or lesson.prerequisite in mastered
        ]

    def next_lesson(self) -> Lesson | None:
        return next((lesson for lesson in self.available() if not lesson.mastered), None)

    def to_dict(self) -> dict:
        return {
            "track_name": self.track_name,
            "bpm": round(self.bpm, 3),
            "progress": round(self.progress, 4),
            "lesson_count": len(self.lessons),
            "lessons": [lesson.to_dict() for lesson in self.lessons],
        }

    def summary_lines(self) -> list[str]:
        lines = [
            f"LESSON PLAN — {self.track_name} ({self.bpm:.1f} BPM)",
            f"  {len(self.lessons)} lessons, {self.progress:.0%} mastered",
            "",
        ]
        mastered = {lesson.index for lesson in self.lessons if lesson.mastered}
        for lesson in self.lessons:
            locked = lesson.prerequisite is not None and lesson.prerequisite not in mastered
            state = (
                "done " if lesson.mastered
                else "lock " if locked
                else "open "
            )
            lines.append(
                f"  [{state}] {lesson.index:2d}. {lesson.title:<40} "
                f"loop {lesson.loop_bars} bar(s), next at {lesson.next_rate:.0%}"
            )
        return lines


#: Steps that are conceptual rather than playable — read, do not drill.
_NON_PLAYABLE = {"setup", "arrangement", "mix", "master"}


def _tempo_ladder(step: Step, difficulty: str) -> list[float]:
    """How gently to ramp this step up to full speed."""
    dense = len(step.events) > 24
    if difficulty == "beginner":
        return [0.6, 0.75, 0.9, 1.0] if dense else [0.75, 0.9, 1.0]
    if difficulty == "intermediate":
        return [0.8, 0.9, 1.0] if dense else [0.9, 1.0]
    return [1.0]


def build_lesson_plan(
    recipe: Recipe, *, difficulty: str = "beginner", beats_per_bar: int = 4
) -> LessonPlan:
    """Turn a build recipe into an ordered, gated lesson plan."""
    plan = LessonPlan(track_name=recipe.project_name, bpm=recipe.bpm)

    index = 0
    previous_playable: int | None = None

    for step in recipe.steps:
        playable = step.category not in _NON_PLAYABLE and bool(step.events)
        index += 1

        if not playable:
            # Still a lesson — you read it and apply it — but with no drilling
            # and no tempo ladder, and it never gates anything behind it.
            plan.lessons.append(
                Lesson(
                    index=index,
                    step=step,
                    title=step.title,
                    tempo_ladder=[1.0],
                    loop_bars=0,
                    prerequisite=None,
                )
            )
            continue

        loop_bars = 1 if step.category == "drums" else min(4, max(1, step.bar_count))
        lesson = Lesson(
            index=index,
            step=step,
            title=step.title,
            tempo_ladder=_tempo_ladder(step, difficulty),
            loop_bars=loop_bars,
            prerequisite=previous_playable,
        )
        plan.lessons.append(lesson)
        previous_playable = index

    log.info(
        "lesson plan: %d lessons (%d playable) for '%s'",
        len(plan.lessons),
        sum(1 for lesson in plan.lessons if lesson.step.category not in _NON_PLAYABLE),
        recipe.project_name,
    )
    return plan


def remediation_drill(lesson: Lesson, summary) -> Step | None:
    """Build a focused drill from a failed attempt.

    Rather than replaying the whole part, this isolates the lane that went
    worst. Practising the thing you got wrong, alone, is the entire reason a
    tool like this beats looping the record.
    """
    if not summary.lane_accuracy or summary.accuracy >= MASTERY_THRESHOLD:
        return None

    worst_lane, worst_accuracy = min(summary.lane_accuracy.items(), key=lambda kv: kv[1])
    if worst_accuracy >= 0.75:
        return None

    events = [e for e in lesson.step.events if e.lane == worst_lane]
    if not events:
        return None

    label = lesson.step.lane_map.get(worst_lane, f"lane {worst_lane}")
    return Step(
        index=lesson.step.index,
        title=f"Drill: {label}",
        category=lesson.step.category,
        explanation=(
            f"You hit {worst_accuracy:.0%} on the {label}. Play only that part until it "
            "is clean, then put the full pattern back together."
        ),
        instructions=[
            f"Only the {label} is on the highway.",
            "Loop it until you clear 90%, then return to the full lesson.",
        ],
        track_name=lesson.step.track_name,
        start_bar=lesson.step.start_bar,
        end_bar=lesson.step.end_bar,
        events=events,
        lane_map={worst_lane: label},
        difficulty=lesson.step.difficulty,
        estimated_minutes=3,
        concepts=lesson.step.concepts,
        confidence=lesson.step.confidence,
    )
