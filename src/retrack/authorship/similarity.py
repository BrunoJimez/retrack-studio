"""Musical similarity: melodic, harmonic, rhythmic, timbral, structural.

Fingerprint matching answers "is this the same recording?". That is the wrong
question for most authorship work. The interesting question is "is this the
same *music*?" — a re-recorded melody, a lifted chord progression, a copied
drum pattern. None of those share a single spectral peak with the original,
and none would be caught by any fingerprint.

Each dimension here is scored separately, because they carry very different
legal and creative weight. Copyright disputes turn overwhelmingly on melody;
chord progressions are essentially never protectable on their own; drum
patterns and timbre almost never are. The report says so explicitly rather
than collapsing everything into one misleading number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from retrack.analysis.features import Chord, DrumAnalysis, MelodicPart, Note, TrackAnalysis
from retrack.logging_setup import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Melodic
# ---------------------------------------------------------------------------


def melodic_ngrams(notes: list[Note], n: int = 4, *, transposition_invariant: bool = True):
    """Pitch-interval n-grams.

    Working in *intervals* rather than absolute pitches is what makes this
    transposition-invariant: a melody moved from A minor to C minor produces
    identical n-grams, and any similarity measure that misses that is trivially
    defeated.
    """
    if len(notes) < n + 1:
        return set()

    ordered = sorted(notes, key=lambda x: x.start)
    pitches = [x.pitch for x in ordered]

    if transposition_invariant:
        sequence = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]
    else:
        sequence = pitches

    return {tuple(sequence[i : i + n]) for i in range(len(sequence) - n + 1)}


def rhythmic_ngrams(notes: list[Note], n: int = 4, *, quantum: float = 0.0625):
    """Inter-onset-interval n-grams, quantised to a fraction of a beat."""
    if len(notes) < n + 1:
        return set()
    ordered = sorted(notes, key=lambda x: x.start)
    intervals = [
        round((ordered[i + 1].start - ordered[i].start) / quantum)
        for i in range(len(ordered) - 1)
    ]
    return {tuple(intervals[i : i + n]) for i in range(len(intervals) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def melodic_similarity(
    parts_a: dict[str, MelodicPart], parts_b: dict[str, MelodicPart]
) -> tuple[float, list[str]]:
    """Best melodic overlap between any pair of parts. Returns ``(score, notes)``."""
    if not parts_a or not parts_b:
        return 0.0, ["no melodic material to compare"]

    best = 0.0
    detail: list[str] = []
    for name_a, part_a in parts_a.items():
        if len(part_a.notes) < 8:
            continue
        for name_b, part_b in parts_b.items():
            if len(part_b.notes) < 8:
                continue
            # Several n-gram lengths: a 3-gram match is weak evidence, a
            # 6-gram match of the same phrase is strong.
            scores = []
            for n, weight in ((3, 0.5), (4, 1.0), (5, 1.3), (6, 1.5)):
                grams_a = melodic_ngrams(part_a.notes, n)
                grams_b = melodic_ngrams(part_b.notes, n)
                if grams_a and grams_b:
                    scores.append(jaccard(grams_a, grams_b) * weight)
            if not scores:
                continue
            score = float(np.mean(scores) / 1.075)  # normalise for the weights
            if score > best:
                best = score
                detail = [
                    f"strongest melodic overlap: '{name_a}' vs '{name_b}' "
                    f"(interval-sequence Jaccard {score:.3f})"
                ]
    return float(np.clip(best, 0.0, 1.0)), detail or ["no comparable melodic parts"]


# ---------------------------------------------------------------------------
# Harmonic
# ---------------------------------------------------------------------------


def chord_sequence(chords: list[Chord], key_root: int) -> list[tuple[int, str]]:
    """Chords as ``(degree_relative_to_key, quality)``, so the key drops out."""
    return [((c.root - key_root) % 12, c.quality) for c in chords]


def harmonic_similarity(
    chords_a: list[Chord], key_a: int, chords_b: list[Chord], key_b: int
) -> tuple[float, list[str]]:
    """Similarity of the chord progressions, transposition-invariant."""
    if len(chords_a) < 2 or len(chords_b) < 2:
        return 0.0, ["not enough harmonic material to compare"]

    sequence_a = chord_sequence(chords_a, key_a)
    sequence_b = chord_sequence(chords_b, key_b)

    scores = []
    for n in (2, 3, 4):
        grams_a = {tuple(sequence_a[i : i + n]) for i in range(len(sequence_a) - n + 1)}
        grams_b = {tuple(sequence_b[i : i + n]) for i in range(len(sequence_b) - n + 1)}
        if grams_a and grams_b:
            scores.append(jaccard(grams_a, grams_b))

    if not scores:
        return 0.0, ["progressions too short to compare"]

    score = float(np.mean(scores))
    shared = set(sequence_a) & set(sequence_b)
    detail = [
        f"chord-progression overlap {score:.3f}; {len(shared)} shared functions",
        "Note: common progressions (i-VI-III-VII and similar) are shared by thousands "
        "of tracks and are not protectable on their own.",
    ]
    return score, detail


# ---------------------------------------------------------------------------
# Rhythmic
# ---------------------------------------------------------------------------


def rhythmic_similarity(
    drums_a: DrumAnalysis | None, drums_b: DrumAnalysis | None
) -> tuple[float, list[str]]:
    """Similarity of the one-bar drum patterns."""
    if drums_a is None or drums_b is None or not drums_a.patterns or not drums_b.patterns:
        return 0.0, ["no drum patterns to compare"]

    shared_kinds = set(drums_a.patterns) & set(drums_b.patterns)
    if not shared_kinds:
        return 0.0, ["no common drum instruments"]

    scores = []
    matched: list[str] = []
    for kind in shared_kinds:
        pattern_a = np.array(drums_a.patterns[kind])
        pattern_b = np.array(drums_b.patterns[kind])
        if pattern_a.size != pattern_b.size or pattern_a.size == 0:
            continue
        binary_a = pattern_a > 0.05
        binary_b = pattern_b > 0.05
        if not binary_a.any() and not binary_b.any():
            continue
        overlap = float((binary_a & binary_b).sum() / max((binary_a | binary_b).sum(), 1))
        scores.append(overlap)
        if overlap > 0.7:
            matched.append(f"{kind} ({overlap:.0%})")

    if not scores:
        return 0.0, ["patterns not comparable"]

    score = float(np.mean(scores))
    detail = [f"drum-pattern overlap {score:.3f}"]
    if matched:
        detail.append("near-identical patterns: " + ", ".join(matched))
    detail.append(
        "Note: drum patterns are functional rather than expressive — "
        "four-on-the-floor is not authorship."
    )
    return score, detail


# ---------------------------------------------------------------------------
# Timbral
# ---------------------------------------------------------------------------


def timbral_similarity(
    embedding_a: np.ndarray, embedding_b: np.ndarray
) -> tuple[float, list[str]]:
    """Cosine similarity of the timbre embeddings."""
    if embedding_a.size == 0 or embedding_b.size == 0:
        return 0.0, ["no timbre embedding available"]
    size = min(embedding_a.size, embedding_b.size)
    a, b = embedding_a[:size], embedding_b[:size]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1e-9:
        return 0.0, ["embedding is degenerate"]
    # Cosine similarity of unit-ish vectors sits in [-1, 1]; remap to [0, 1].
    raw = float(a @ b / norm)
    score = float(np.clip((raw + 1.0) / 2.0, 0.0, 1.0))
    return score, [
        f"timbre-embedding cosine similarity {raw:.3f}",
        "Note: this measures production and sound-design character, which is "
        "genre convention as much as authorship.",
    ]


# ---------------------------------------------------------------------------
# Structural
# ---------------------------------------------------------------------------


def structural_similarity(
    analysis_a: TrackAnalysis, analysis_b: TrackAnalysis
) -> tuple[float, list[str]]:
    """Similarity of the arrangement: section labels and their bar lengths."""
    if not analysis_a.structure or not analysis_b.structure:
        return 0.0, ["no structure to compare"]

    a = [(s.label, s.bar_length) for s in analysis_a.structure.segments]
    b = [(s.label, s.bar_length) for s in analysis_b.structure.segments]
    if not a or not b:
        return 0.0, ["no sections detected"]

    labels_a = [x[0] for x in a]
    labels_b = [x[0] for x in b]
    label_score = jaccard(set(labels_a), set(labels_b))

    # Sequence agreement via longest common subsequence.
    lcs = _lcs_length(labels_a, labels_b)
    sequence_score = 2.0 * lcs / max(len(labels_a) + len(labels_b), 1)

    tempo_a = analysis_a.bpm
    tempo_b = analysis_b.bpm
    tempo_score = (
        float(np.exp(-abs(tempo_a - tempo_b) / 6.0)) if tempo_a > 0 and tempo_b > 0 else 0.0
    )

    score = float(0.35 * label_score + 0.45 * sequence_score + 0.20 * tempo_score)
    return score, [
        f"section-sequence agreement {sequence_score:.3f}, "
        f"tempo difference {abs(tempo_a - tempo_b):.1f} BPM",
        "Note: arrangement conventions are shared across an entire genre.",
    ]


def _lcs_length(a: list, b: list) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for item_a in a:
        current = [0] * (len(b) + 1)
        for j, item_b in enumerate(b, start=1):
            current[j] = previous[j - 1] + 1 if item_a == item_b else max(previous[j], current[j - 1])
        previous = current
    return previous[-1]


# ---------------------------------------------------------------------------
# Combined
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SimilarityBreakdown:
    melodic: float = 0.0
    harmonic: float = 0.0
    rhythmic: float = 0.0
    timbral: float = 0.0
    structural: float = 0.0
    #: Fingerprint agreement — near 1 means literally the same audio.
    acoustic: float = 0.0
    details: dict[str, list[str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.details is None:
            self.details = {}

    def weighted(self, weights: dict[str, float]) -> float:
        total = sum(weights.values()) or 1.0
        return float(
            (
                weights.get("melodic", 0.0) * self.melodic
                + weights.get("harmonic", 0.0) * self.harmonic
                + weights.get("rhythmic", 0.0) * self.rhythmic
                + weights.get("timbral", 0.0) * self.timbral
                + weights.get("structural", 0.0) * self.structural
            )
            / total
        )

    def to_dict(self) -> dict:
        return {
            "melodic": round(self.melodic, 4),
            "harmonic": round(self.harmonic, 4),
            "rhythmic": round(self.rhythmic, 4),
            "timbral": round(self.timbral, 4),
            "structural": round(self.structural, 4),
            "acoustic": round(self.acoustic, 4),
            "details": dict(self.details),
        }


def compare(analysis_a: TrackAnalysis, analysis_b: TrackAnalysis) -> SimilarityBreakdown:
    """Compare two analysed tracks across every musical dimension."""
    breakdown = SimilarityBreakdown()

    breakdown.melodic, melodic_detail = melodic_similarity(analysis_a.parts, analysis_b.parts)
    breakdown.details["melodic"] = melodic_detail

    if analysis_a.tonal and analysis_b.tonal:
        breakdown.harmonic, harmonic_detail = harmonic_similarity(
            analysis_a.tonal.chords, analysis_a.tonal.key_root,
            analysis_b.tonal.chords, analysis_b.tonal.key_root,
        )
        breakdown.details["harmonic"] = harmonic_detail

    breakdown.rhythmic, rhythmic_detail = rhythmic_similarity(analysis_a.drums, analysis_b.drums)
    breakdown.details["rhythmic"] = rhythmic_detail

    if analysis_a.timbre and analysis_b.timbre:
        breakdown.timbral, timbral_detail = timbral_similarity(
            analysis_a.timbre.embedding, analysis_b.timbre.embedding
        )
        breakdown.details["timbral"] = timbral_detail

    breakdown.structural, structural_detail = structural_similarity(analysis_a, analysis_b)
    breakdown.details["structural"] = structural_detail

    return breakdown
