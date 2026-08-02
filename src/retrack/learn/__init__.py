"""Learn mode: practise a track the way a rhythm game teaches one.

The model is the same one that works for piano tutorials and rhythm games —
show what is coming, judge what was played, and give feedback specific enough
to act on. What makes it useful here is that the material is not a fixed
lesson: it is generated from the analysis of whatever track you loaded.
"""

from retrack.learn.highway import (
    Highway,
    HighwayNote,
    HitResult,
    Judgement,
    SessionSummary,
    build_highway,
)
from retrack.learn.lessons import Lesson, LessonPlan, build_lesson_plan

__all__ = [
    "Highway",
    "HighwayNote",
    "HitResult",
    "Judgement",
    "Lesson",
    "LessonPlan",
    "SessionSummary",
    "build_highway",
    "build_lesson_plan",
]
