"""Setlist planning and harmonic mixing suggestions.

Given a crate of analysed tracks, this suggests what to play next and in what
order, using the two things that actually determine whether a transition
works: tempo proximity and harmonic compatibility.

The energy curve matters too, and is the part most tools ignore. A set that
sits at maximum energy for two hours is exhausting; the planner deliberately
shapes a rise and a release.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from retrack.analysis.features import TrackAnalysis
from retrack.logging_setup import get_logger

log = get_logger(__name__)

#: How far the pitch fader can go before time-stretching becomes audible.
DEFAULT_TEMPO_TOLERANCE = 0.06


@dataclass(slots=True)
class SetlistEntry:
    analysis: TrackAnalysis
    #: Suggested play order, 1-based.
    position: int = 0
    #: Compatibility with the previous entry, 0-1.
    transition_score: float = 0.0
    transition_notes: list[str] = field(default_factory=list)
    #: Pitch adjustment needed, as a percentage.
    pitch_adjust_pct: float = 0.0

    @property
    def name(self) -> str:
        return self.analysis.display_name

    def to_dict(self) -> dict:
        return {
            "position": self.position,
            "name": self.name,
            "bpm": round(self.analysis.bpm, 2),
            "key": self.analysis.key_name,
            "camelot": self.analysis.camelot,
            "energy": round(self.analysis.energy_level, 3),
            "duration": round(self.analysis.duration, 1),
            "transition_score": round(self.transition_score, 3),
            "pitch_adjust_pct": round(self.pitch_adjust_pct, 2),
            "notes": list(self.transition_notes),
        }


def camelot_distance(a: str, b: str) -> int:
    """Steps around the Camelot wheel between two keys. 99 means incompatible."""
    if not a or not b or a == "?" or b == "?":
        return 99
    try:
        number_a, letter_a = int(a[:-1]), a[-1]
        number_b, letter_b = int(b[:-1]), b[-1]
    except (ValueError, IndexError):
        return 99

    if a == b:
        return 0
    if letter_a == letter_b:
        # Distance around a 12-position wheel.
        return min((number_a - number_b) % 12, (number_b - number_a) % 12)
    if number_a == number_b:
        return 1  # relative major/minor — a standard, smooth move
    # Different letter *and* different number: an energy-boost move only if
    # it is +7 on the wheel, otherwise a clash.
    if (number_b - number_a) % 12 == 7:
        return 2
    return 99


def transition_quality(
    current: TrackAnalysis,
    candidate: TrackAnalysis,
    *,
    tempo_tolerance: float = DEFAULT_TEMPO_TOLERANCE,
) -> tuple[float, list[str], float]:
    """Score a transition. Returns ``(score, notes, pitch_adjust_pct)``."""
    notes: list[str] = []

    # -- tempo --------------------------------------------------------------
    bpm_a, bpm_b = current.bpm, candidate.bpm
    pitch_adjust = 0.0
    if bpm_a > 0 and bpm_b > 0:
        ratio = bpm_a / bpm_b
        # Consider half/double time, which is a legitimate and common move.
        options = [(ratio, ""), (ratio * 2, " (double time)"), (ratio / 2, " (half time)")]
        best_ratio, note = min(options, key=lambda item: abs(item[0] - 1.0))
        deviation = abs(best_ratio - 1.0)
        pitch_adjust = (best_ratio - 1.0) * 100.0

        if deviation <= 0.01:
            tempo_score = 1.0
            notes.append(f"Tempos already match ({bpm_b:.1f} BPM){note}.")
        elif deviation <= tempo_tolerance:
            tempo_score = 1.0 - deviation / tempo_tolerance * 0.35
            notes.append(
                f"{bpm_b:.1f} → {bpm_a:.1f} BPM needs {pitch_adjust:+.1f}% on the "
                f"pitch fader{note}."
            )
        else:
            tempo_score = max(0.0, 0.65 - (deviation - tempo_tolerance) * 6.0)
            notes.append(
                f"{abs(bpm_a - bpm_b):.1f} BPM apart — beyond a comfortable pitch "
                "range, so you would need a tempo-shifting transition."
            )
    else:
        tempo_score = 0.3
        notes.append("Tempo unknown for one of the tracks.")

    # -- key ----------------------------------------------------------------
    distance = camelot_distance(current.camelot, candidate.camelot)
    if distance == 0:
        key_score = 1.0
        notes.append(f"Same key ({candidate.camelot}).")
    elif distance == 1:
        key_score = 0.9
        notes.append(f"{candidate.camelot} is one step from {current.camelot} — smooth.")
    elif distance == 2:
        key_score = 0.7
        notes.append(f"{candidate.camelot} lifts the energy (+7 on the wheel).")
    elif distance <= 4:
        key_score = 0.35
        notes.append(f"{candidate.camelot} is {distance} steps away — use EQ to hide it.")
    else:
        key_score = 0.1
        notes.append(
            f"{candidate.camelot} clashes with {current.camelot}. Mix through a "
            "percussive section or cut the melodic content."
        )

    # -- energy -------------------------------------------------------------
    delta = candidate.energy_level - current.energy_level
    if -0.08 <= delta <= 0.18:
        energy_score = 1.0
    elif delta > 0.18:
        energy_score = max(0.35, 1.0 - (delta - 0.18) * 2.2)
        notes.append(f"Energy jumps {delta:+.0%} — a big lift.")
    else:
        energy_score = max(0.25, 1.0 + delta * 2.0)
        notes.append(f"Energy drops {delta:+.0%} — the floor will feel it.")

    score = float(0.42 * tempo_score + 0.38 * key_score + 0.20 * energy_score)
    return score, notes, pitch_adjust


def suggest_next(
    current: TrackAnalysis,
    crate: list[TrackAnalysis],
    *,
    limit: int = 8,
    tempo_tolerance: float = DEFAULT_TEMPO_TOLERANCE,
) -> list[SetlistEntry]:
    """Rank what to play after *current*."""
    entries: list[SetlistEntry] = []
    for candidate in crate:
        if candidate.source_path == current.source_path:
            continue
        score, notes, pitch = transition_quality(
            current, candidate, tempo_tolerance=tempo_tolerance
        )
        entries.append(
            SetlistEntry(
                analysis=candidate,
                transition_score=score,
                transition_notes=notes,
                pitch_adjust_pct=pitch,
            )
        )
    entries.sort(key=lambda e: -e.transition_score)
    return entries[:limit]


def plan_set(
    crate: list[TrackAnalysis],
    *,
    start: TrackAnalysis | None = None,
    length: int | None = None,
    shape: str = "arc",
    tempo_tolerance: float = DEFAULT_TEMPO_TOLERANCE,
) -> list[SetlistEntry]:
    """Order a crate into a set.

    *shape* controls the energy trajectory:

    * ``"arc"`` — build to a peak two-thirds through, then bring it down. This
      is how most club sets are actually structured.
    * ``"rise"`` — monotonically increasing, for a warm-up or opening slot.
    * ``"flat"`` — hold a level, for background or a bar set.

    The algorithm is greedy: at each position, pick the unplayed track that
    best balances transition quality against how close it is to the energy the
    shape wants at that point. Greedy is the right choice here — a globally
    optimal ordering is a travelling-salesman problem, and a DJ needs a good
    answer in a second, not a perfect one in an hour.
    """
    if not crate:
        return []

    remaining = list(crate)
    target_length = min(length or len(remaining), len(remaining))

    if start is not None and start in remaining:
        current = start
        remaining.remove(start)
    else:
        # Open with the lowest-energy track for an arc or a rise.
        current = min(remaining, key=lambda a: a.energy_level) if shape != "flat" else remaining[0]
        remaining.remove(current)

    plan = [SetlistEntry(analysis=current, position=1, transition_score=1.0,
                         transition_notes=["Opening track."])]

    for position in range(2, target_length + 1):
        progress = (position - 1) / max(target_length - 1, 1)
        if shape == "rise":
            target_energy = 0.25 + progress * 0.7
        elif shape == "flat":
            target_energy = current.energy_level
        else:  # arc
            peak = 0.68
            target_energy = (
                0.25 + (progress / peak) * 0.7 if progress <= peak
                else 0.95 - ((progress - peak) / (1 - peak)) * 0.45
            )

        best: tuple[float, SetlistEntry] | None = None
        for candidate in remaining:
            score, notes, pitch = transition_quality(
                current, candidate, tempo_tolerance=tempo_tolerance
            )
            energy_fit = 1.0 - min(1.0, abs(candidate.energy_level - target_energy) / 0.5)
            combined = 0.68 * score + 0.32 * energy_fit
            entry = SetlistEntry(
                analysis=candidate, position=position, transition_score=score,
                transition_notes=notes, pitch_adjust_pct=pitch,
            )
            if best is None or combined > best[0]:
                best = (combined, entry)

        if best is None:
            break
        plan.append(best[1])
        remaining.remove(best[1].analysis)
        current = best[1].analysis

    log.info(
        "planned a %d-track set (%s), mean transition score %.2f",
        len(plan), shape,
        float(np.mean([e.transition_score for e in plan[1:]])) if len(plan) > 1 else 1.0,
    )
    return plan


def format_setlist(plan: list[SetlistEntry]) -> str:
    """Render a set plan as text you could print and take to the booth."""
    if not plan:
        return "Empty set."

    total = sum(e.analysis.duration for e in plan)
    lines = [
        f"SET PLAN — {len(plan)} tracks, {total / 60:.0f} minutes",
        "",
        f"{'#':>2}  {'BPM':>6}  {'KEY':<5}  {'ENERGY':>6}  {'FIT':>5}  TRACK",
        "-" * 92,
    ]
    for entry in plan:
        analysis = entry.analysis
        lines.append(
            f"{entry.position:>2}  {analysis.bpm:>6.1f}  {analysis.camelot:<5}  "
            f"{analysis.energy_level * 100:>5.0f}%  "
            f"{entry.transition_score * 100:>4.0f}%  {entry.name[:44]}"
        )
        for note in entry.transition_notes[:2]:
            lines.append(f"{'':>25}{note}")
    return "\n".join(lines)
