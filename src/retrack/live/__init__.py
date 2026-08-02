"""Live performance: decks, mixer, sync, recording and set planning."""

from retrack.live.deck import Deck, DeckState, HotCue, LoopState
from retrack.live.engine import EngineStats, LiveEngine
from retrack.live.mixer import ChannelStrip, Mixer, crossfader_gains
from retrack.live.setlist import (
    SetlistEntry,
    camelot_distance,
    format_setlist,
    plan_set,
    suggest_next,
    transition_quality,
)

__all__ = [
    "ChannelStrip",
    "Deck",
    "DeckState",
    "EngineStats",
    "HotCue",
    "LiveEngine",
    "LoopState",
    "Mixer",
    "SetlistEntry",
    "camelot_distance",
    "crossfader_gains",
    "format_setlist",
    "plan_set",
    "suggest_next",
    "transition_quality",
]
