"""Analysis: everything RETRACK can measure about a piece of audio.

The public surface is deliberately small — :func:`analyze_file` and the
feature dataclasses. Individual stage modules can be imported directly when
you want just one measurement, and each is usable standalone.
"""

from retrack.analysis.features import (
    Chord,
    DrumAnalysis,
    DrumHit,
    EffectGuess,
    Estimate,
    LyricsAnalysis,
    MelodicPart,
    MixAnalysis,
    Note,
    RhythmAnalysis,
    Segment,
    SoundDesignGuess,
    StemInfo,
    StructureAnalysis,
    TimbreAnalysis,
    TonalAnalysis,
    TrackAnalysis,
)
from retrack.analysis.pipeline import AnalysisPipeline, analyze_file

__all__ = [
    "AnalysisPipeline",
    "Chord",
    "DrumAnalysis",
    "DrumHit",
    "EffectGuess",
    "Estimate",
    "LyricsAnalysis",
    "MelodicPart",
    "MixAnalysis",
    "Note",
    "RhythmAnalysis",
    "Segment",
    "SoundDesignGuess",
    "StemInfo",
    "StructureAnalysis",
    "TimbreAnalysis",
    "TonalAnalysis",
    "TrackAnalysis",
    "analyze_file",
]
