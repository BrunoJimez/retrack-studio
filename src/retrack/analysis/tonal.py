"""Key, tuning, chroma and chord recognition.

Design notes
------------
**Tuning first.** Everything downstream depends on the chroma bins lining up
with actual semitones. A track mastered from a pitched-up vinyl rip, or one
deliberately tuned to 432 Hz, will smear across bins and degrade both key and
chord estimates. So the reference pitch is measured before any chroma is
computed, and the CQT is re-centred on it.

**CQT, not FFT-chroma.** A linear-frequency STFT gives roughly one bin per
semitone at 250 Hz and thirty bins per semitone at 8 kHz — the bass, where the
harmonic root actually lives, is the worst resolved. The constant-Q transform
puts equal resolution on every octave, which is what the problem needs.

**Key profiles.** Krumhansl-Schmuckler profiles come from probe-tone
experiments on classical music and systematically over-predict the relative
major in minor-key pop. RETRACK evaluates several published profile sets and
combines them, which measurably reduces relative-key confusion on electronic
material.

References
----------
- Krumhansl, *Cognitive Foundations of Musical Pitch* (1990).
- Temperley, "What's key for key? The Krumhansl-Schmuckler algorithm
  reconsidered", Music Perception 17(1), 1999.
- Albrecht & Shanahan, "The use of large corpora to train a new type of
  key-finding algorithm", Music Perception 31(1), 2013.
- Harte et al., "Symbolic representation of musical chords", ISMIR 2005.
"""

from __future__ import annotations

import numpy as np

from retrack.analysis.features import PITCH_CLASSES, Chord, Estimate, TonalAnalysis
from retrack.logging_setup import get_logger

log = get_logger(__name__)

HOP = 512
#: Chroma is computed at a coarser hop than onsets. Harmony moves at ~1 Hz;
#: resolving it at 86 Hz costs four times the CQT work for no benefit.
CHROMA_HOP = 2048


def _subdivide(points: np.ndarray, factor: int) -> np.ndarray:
    """Insert *factor*-1 evenly spaced points between consecutive *points*."""
    if points.size < 2 or factor <= 1:
        return points
    segments = [
        points[i] + (points[i + 1] - points[i]) * np.arange(factor) / factor
        for i in range(points.size - 1)
    ]
    return np.concatenate([*segments, points[-1:]])


# ---------------------------------------------------------------------------
# Key profiles
# ---------------------------------------------------------------------------

#: Each entry is (major_profile, minor_profile, weight).
KEY_PROFILES: dict[str, tuple[np.ndarray, np.ndarray, float]] = {
    "krumhansl": (
        np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]),
        np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
        1.0,
    ),
    "temperley": (
        np.array([5.00, 2.00, 3.50, 2.00, 4.50, 4.00, 2.00, 4.50, 2.00, 3.50, 1.50, 4.00]),
        np.array([5.00, 2.00, 3.50, 4.50, 2.00, 4.00, 2.00, 4.50, 3.50, 2.00, 1.50, 4.00]),
        1.1,
    ),
    "albrecht": (
        np.array([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081]),
        np.array([0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052]),
        1.3,
    ),
    #: Flat-ish profile emphasising the tonic triad. Electronic music often has
    #: a very small pitch-class vocabulary, where corpus profiles overfit.
    "triad": (
        np.array([1.00, 0.10, 0.45, 0.15, 0.75, 0.50, 0.15, 0.85, 0.15, 0.45, 0.20, 0.40]),
        np.array([1.00, 0.10, 0.45, 0.75, 0.15, 0.50, 0.15, 0.85, 0.45, 0.15, 0.50, 0.20]),
        0.9,
    ),
}


# ---------------------------------------------------------------------------
# Chord templates
# ---------------------------------------------------------------------------


def _template(intervals: tuple[int, ...], weights: tuple[float, ...] | None = None) -> np.ndarray:
    vector = np.zeros(12, dtype=np.float64)
    values = weights or tuple(1.0 for _ in intervals)
    for interval, weight in zip(intervals, values, strict=False):
        vector[interval % 12] += weight
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


#: Chord vocabulary. The root weight is highest and the fifth is
#: de-emphasised, because the fifth is shared by too many qualities to
#: discriminate and its harmonic partials leak from the root anyway.
CHORD_TEMPLATES: dict[str, np.ndarray] = {
    "maj": _template((0, 4, 7), (1.0, 0.9, 0.6)),
    "min": _template((0, 3, 7), (1.0, 0.9, 0.6)),
    "dim": _template((0, 3, 6), (1.0, 0.9, 0.8)),
    "aug": _template((0, 4, 8), (1.0, 0.9, 0.8)),
    "sus2": _template((0, 2, 7), (1.0, 0.85, 0.7)),
    "sus4": _template((0, 5, 7), (1.0, 0.85, 0.7)),
    "maj7": _template((0, 4, 7, 11), (1.0, 0.8, 0.5, 0.75)),
    "min7": _template((0, 3, 7, 10), (1.0, 0.8, 0.5, 0.75)),
    "dom7": _template((0, 4, 7, 10), (1.0, 0.8, 0.5, 0.8)),
    "min7b5": _template((0, 3, 6, 10), (1.0, 0.8, 0.7, 0.75)),
    "dim7": _template((0, 3, 6, 9), (1.0, 0.85, 0.8, 0.8)),
    "maj6": _template((0, 4, 7, 9), (1.0, 0.8, 0.5, 0.7)),
    "min6": _template((0, 3, 7, 9), (1.0, 0.8, 0.5, 0.7)),
    "add9": _template((0, 2, 4, 7), (1.0, 0.6, 0.8, 0.5)),
    "min9": _template((0, 3, 7, 10, 2), (1.0, 0.8, 0.45, 0.65, 0.55)),
    "maj9": _template((0, 4, 7, 11, 2), (1.0, 0.8, 0.45, 0.6, 0.55)),
    "dom9": _template((0, 4, 7, 10, 2), (1.0, 0.8, 0.45, 0.7, 0.55)),
}

VOCABULARIES = {
    "triads": ("maj", "min", "dim", "aug", "sus2", "sus4"),
    "sevenths": ("maj", "min", "dim", "aug", "sus2", "sus4", "maj7", "min7", "dom7", "min7b5"),
    "extended": tuple(CHORD_TEMPLATES),
}

#: Prior on chord complexity, in cosine-similarity units, subtracted from the
#: template match score.
#:
#: This correction is not cosmetic. A five-note template, once L2-normalised,
#: spreads its weight over more bins, and a *dense* chroma frame — one smeared
#: by drums, a filter sweep, or reverb — correlates better with it than with a
#: clean triad, regardless of what is actually being played. Left uncorrected,
#: every ambiguous passage in the track resolves to some 9th chord, and
#: because those spurious chords tend to be long, they then dominate the
#: duration-weighted key estimate too.
#:
#: The magnitudes are small relative to a real quality difference (~0.15-0.3
#: of cosine similarity), so genuine extended harmony still wins.
CHORD_PRIORS: dict[str, float] = {
    "maj": 0.00, "min": 0.00,
    "dom7": -0.020, "min7": -0.020, "maj7": -0.025,
    "sus4": -0.035, "sus2": -0.035,
    "dim": -0.045, "aug": -0.055, "min7b5": -0.050, "dim7": -0.055,
    "maj6": -0.055, "min6": -0.055, "add9": -0.050,
    "min9": -0.075, "maj9": -0.080, "dom9": -0.075,
}


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------


def estimate_tuning(y: np.ndarray, sr: int) -> tuple[float, float]:
    """Return ``(reference_hz, cents_offset)``.

    Works by measuring where spectral peaks fall relative to the equal-tempered
    grid and taking the circular mean of the deviations. Circular, because a
    deviation of +49 cents and one of -49 cents are nearly the same thing.
    """
    import librosa

    try:
        offset = float(librosa.estimate_tuning(y=y, sr=sr, resolution=0.01))
    except Exception as exc:
        log.debug("tuning estimation failed: %s", exc)
        return 440.0, 0.0

    cents = offset * 100.0
    reference = 440.0 * (2.0 ** (offset / 12.0))
    if abs(cents) > 2.0:
        log.info("tuning: %.1f cents off A440 (reference ≈ %.1f Hz)", cents, reference)
    return float(reference), float(cents)


# ---------------------------------------------------------------------------
# Chroma
# ---------------------------------------------------------------------------


def compute_chroma(
    y: np.ndarray,
    sr: int,
    *,
    tuning_offset: float = 0.0,
    hop: int = HOP,
    harmonic_only: bool = True,
) -> np.ndarray:
    """Beat-agnostic CQT chroma, ``(12, frames)``, each frame L2-normalised.

    *harmonic_only* runs HPSS first. Percussion contributes broadband energy to
    every chroma bin equally, which flattens the profile and costs real
    accuracy on drum-heavy material — exactly what this program analyses.
    """
    import librosa

    signal = y
    if harmonic_only:
        # High-pass before HPSS. A kick drum is not percussive in the sense
        # HPSS means: its body is a decaying sine whose pitch glides from
        # ~120 Hz to ~45 Hz, so HPSS classifies it as *harmonic* and leaves it
        # in. In the bottom CQT octave that glide sweeps across three or four
        # adjacent semitones, and in any passage where the melodic content is
        # filtered down — a build-up, a breakdown — the kick becomes the
        # loudest thing in the chroma and invents a chromatic cluster chord
        # that then holds for the whole section.
        try:
            from retrack.audio.dsp import butter_filter

            signal = butter_filter(y, sr, 110.0, btype="high", order=4)
        except Exception as exc:
            log.debug("pre-chroma high-pass failed: %s", exc)
        try:
            signal = librosa.effects.harmonic(signal, margin=3.0)
        except Exception as exc:
            log.debug("HPSS failed, using the full signal for chroma: %s", exc)

    try:
        # Start at C3, not C2. Everything below it in this repertoire is kick
        # and sub-bass, which carry no usable chord information but plenty of
        # energy. The bass *line*'s contribution to the root is recovered
        # separately from the isolated bass stem, where it can be measured
        # without the drums on top of it.
        chroma = librosa.feature.chroma_cqt(
            y=signal,
            sr=sr,
            hop_length=hop,
            tuning=tuning_offset / 100.0,
            fmin=librosa.note_to_hz("C3"),
            n_octaves=5,
            bins_per_octave=36,
        )
    except Exception as exc:
        log.warning("CQT chroma failed (%s); falling back to STFT chroma", exc)
        chroma = librosa.feature.chroma_stft(y=signal, sr=sr, hop_length=hop)

    # Per-frame L2 normalisation: we care about the *shape* of the pitch-class
    # profile, not how loud the frame is.
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    return (chroma / np.maximum(norms, 1e-9)).astype(np.float32)


def beat_synchronous(chroma: np.ndarray, beats: np.ndarray, sr: int, hop: int = HOP) -> np.ndarray:
    """Median-aggregate chroma between beat boundaries.

    Beat-synchronous features are both cheaper and better: they suppress
    transient smear and align the analysis to the musical unit that chords
    actually change on.
    """
    if beats.size < 2 or chroma.shape[1] == 0:
        return chroma
    frames = np.clip((beats * sr / hop).astype(int), 0, chroma.shape[1] - 1)
    frames = np.unique(frames)
    if frames.size < 2:
        return chroma
    out = np.zeros((12, frames.size - 1), dtype=np.float32)
    for i in range(frames.size - 1):
        a, b = frames[i], max(frames[i] + 1, frames[i + 1])
        out[:, i] = np.median(chroma[:, a:b], axis=1)
    norms = np.linalg.norm(out, axis=0, keepdims=True)
    return out / np.maximum(norms, 1e-9)


# ---------------------------------------------------------------------------
# Key detection
# ---------------------------------------------------------------------------


def _correlate_profiles(pcp: np.ndarray) -> list[tuple[int, str, float]]:
    """Score all 24 keys against the pitch-class profile, best first."""
    profile = pcp - pcp.mean()
    norm = np.linalg.norm(profile)
    if norm < 1e-9:
        return [(0, "major", 0.0)]
    profile = profile / norm

    scores: dict[tuple[int, str], float] = {}
    total_weight = sum(w for _, _, w in KEY_PROFILES.values())

    for major, minor, weight in KEY_PROFILES.values():
        for mode, template in (("major", major), ("minor", minor)):
            centred = template - template.mean()
            centred = centred / max(np.linalg.norm(centred), 1e-9)
            for root in range(12):
                rotated = np.roll(centred, root)
                key = (root, mode)
                scores[key] = scores.get(key, 0.0) + weight * float(profile @ rotated)

    ranked = sorted(
        ((root, mode, score / total_weight) for (root, mode), score in scores.items()),
        key=lambda item: item[2],
        reverse=True,
    )
    return ranked


def detect_key(
    chroma: np.ndarray,
    *,
    bass_chroma: np.ndarray | None = None,
) -> tuple[int, str, float, list[tuple[str, float]], np.ndarray]:
    """Return ``(root, mode, confidence, alternatives, pitch_class_distribution)``.

    When *bass_chroma* is supplied it is blended in at low weight. The bass
    line carries strong evidence for the tonic that the full-range chroma
    dilutes, and it is the single cheapest way to reduce relative-major /
    relative-minor confusion.
    """
    if chroma.size == 0:
        return 0, "major", 0.0, [], np.zeros(12)

    pcp = chroma.mean(axis=1)
    if bass_chroma is not None and bass_chroma.size:
        bass_pcp = bass_chroma.mean(axis=1)
        bass_pcp = bass_pcp / max(bass_pcp.sum(), 1e-9)
        pcp = 0.75 * (pcp / max(pcp.sum(), 1e-9)) + 0.25 * bass_pcp

    distribution = pcp / max(pcp.sum(), 1e-9)
    ranked = _correlate_profiles(distribution)

    root, mode, best = ranked[0]
    runner_up = ranked[1][2] if len(ranked) > 1 else 0.0

    # Confidence from the margin over the runner-up, not the raw correlation:
    # a correlation of 0.9 means nothing if the second-best is also 0.89.
    margin = (best - runner_up) / max(abs(best), 1e-9)
    confidence = float(np.clip(0.35 + margin * 2.5, 0.05, 0.97))

    alternatives = [
        (f"{PITCH_CLASSES[r]} {m}", float(np.clip(s / max(best, 1e-9), 0.0, 1.0)))
        for r, m, s in ranked[1:5]
    ]
    return root, mode, confidence, alternatives, distribution


#: Diatonic chord qualities by scale degree, as (semitone, allowed qualities).
#: The minor set includes the harmonic-minor dominant (V major / V7), because
#: it is ubiquitous and a natural-minor-only table mislabels it as borrowed.
_DIATONIC_MAJOR = {
    0: ("maj", "maj7", "maj9", "maj6", "add9", "sus2", "sus4"),
    2: ("min", "min7", "min9", "min6"),
    4: ("min", "min7"),
    5: ("maj", "maj7", "maj9", "maj6", "add9"),
    7: ("maj", "dom7", "dom9", "sus4", "sus2"),
    9: ("min", "min7", "min9"),
    11: ("dim", "min7b5"),
}
_DIATONIC_MINOR = {
    0: ("min", "min7", "min9", "min6"),
    2: ("dim", "min7b5"),
    3: ("maj", "maj7", "maj9", "add9"),
    5: ("min", "min7", "min9", "sus4"),
    7: ("min", "min7", "maj", "dom7", "dom9"),
    8: ("maj", "maj7", "maj9"),
    10: ("maj", "dom7", "maj9"),
}


def refine_key_with_chords(
    ranked: list[tuple[int, str, float]], chords: list[Chord]
) -> tuple[list[tuple[int, str, float]], str]:
    """Re-rank key candidates using the detected chord sequence.

    Pitch-class profiles cannot separate a key from its relative: A minor and
    C major contain exactly the same seven notes, so any statistic built from
    note *content* is blind to the difference. This is the single largest
    error source in key detection, and it matters directly for a DJ — 8B and
    5A are not interchangeable on the Camelot wheel.

    Chord *function* does separate them. Three cues are combined:

    * **Diatonic coverage** — how much of the track's chord time fits the key.
    * **Tonic weight** — how much time is spent on the tonic chord, with the
      quality that matches the mode (Am in A minor, not A major).
    * **Cadential position** — the first and last chords of a loop are
      overwhelmingly the tonic in this repertoire.
    """
    if not chords:
        return ranked, "profile only (no chords available)"

    total = sum(c.duration for c in chords) or 1.0
    first_root = chords[0].root
    last_root = chords[-1].root

    # Time spent on each (root, quality) pair.
    weight: dict[tuple[int, str], float] = {}
    for chord in chords:
        key = (chord.root, chord.quality)
        weight[key] = weight.get(key, 0.0) + chord.duration

    rescored: list[tuple[int, str, float]] = []
    for root, mode, profile_score in ranked:
        table = _DIATONIC_MAJOR if mode == "major" else _DIATONIC_MINOR
        coverage = 0.0
        for (chord_root, quality), duration in weight.items():
            degree = (chord_root - root) % 12
            allowed = table.get(degree)
            if allowed and quality in allowed:
                coverage += duration
            elif allowed:
                coverage += duration * 0.35  # right root, borrowed quality
        coverage /= total

        tonic_qualities = table[0]
        tonic = sum(
            duration
            for (chord_root, quality), duration in weight.items()
            if chord_root == root and quality in tonic_qualities
        ) / total

        cadence = 0.0
        if first_root == root:
            cadence += 0.5
        if last_root == root:
            cadence += 0.5

        combined = (
            0.45 * profile_score
            + 0.25 * coverage
            + 0.20 * tonic
            + 0.10 * cadence
        )
        rescored.append((root, mode, combined))

    rescored.sort(key=lambda item: item[2], reverse=True)
    changed = rescored[0][:2] != ranked[0][:2]
    note = (
        f"chord evidence moved the key from {PITCH_CLASSES[ranked[0][0]]} {ranked[0][1]} "
        f"to {PITCH_CLASSES[rescored[0][0]]} {rescored[0][1]}"
        if changed
        else "chord evidence agrees with the pitch-class profile"
    )
    return rescored, note


def detect_key_changes(
    chroma: np.ndarray, sr: int, hop: int = HOP, window_s: float = 20.0
) -> list[tuple[float, int, str, float]]:
    """Sliding-window key detection. Returns only the points where it changes."""
    if chroma.shape[1] < 16:
        return []
    frames_per_window = max(8, int(window_s * sr / hop))
    step = max(4, frames_per_window // 3)

    changes: list[tuple[float, int, str, float]] = []
    previous: tuple[int, str] | None = None
    for start in range(0, chroma.shape[1] - frames_per_window + 1, step):
        window = chroma[:, start : start + frames_per_window]
        root, mode, confidence, _, _ = detect_key(window)
        if confidence < 0.45:
            continue
        if previous is None or (root, mode) != previous:
            changes.append((start * hop / sr, root, mode, confidence))
            previous = (root, mode)
    return changes


def scale_conformity(chroma: np.ndarray, root: int, mode: str) -> float:
    """Fraction of chroma energy that falls inside the detected diatonic scale."""
    if chroma.size == 0:
        return 0.0
    intervals = (0, 2, 4, 5, 7, 9, 11) if mode == "major" else (0, 2, 3, 5, 7, 8, 10)
    mask = np.zeros(12, dtype=bool)
    for interval in intervals:
        mask[(root + interval) % 12] = True
    total = chroma.sum()
    return float(chroma[mask].sum() / total) if total > 1e-9 else 0.0


def name_mode(chroma: np.ndarray, root: int) -> str:
    """Pick the best-fitting church mode / common scale for the given tonic."""
    scales = {
        "ionian (major)": (0, 2, 4, 5, 7, 9, 11),
        "aeolian (natural minor)": (0, 2, 3, 5, 7, 8, 10),
        "dorian": (0, 2, 3, 5, 7, 9, 10),
        "phrygian": (0, 1, 3, 5, 7, 8, 10),
        "lydian": (0, 2, 4, 6, 7, 9, 11),
        "mixolydian": (0, 2, 4, 5, 7, 9, 10),
        "locrian": (0, 1, 3, 5, 6, 8, 10),
        "harmonic minor": (0, 2, 3, 5, 7, 8, 11),
        "phrygian dominant": (0, 1, 4, 5, 7, 8, 10),
        "minor pentatonic": (0, 3, 5, 7, 10),
    }
    if chroma.size == 0:
        return "unknown"
    pcp = chroma.mean(axis=1)
    pcp = pcp / max(pcp.sum(), 1e-9)

    best_name, best_score = "unknown", -np.inf
    for name, intervals in scales.items():
        inside = sum(pcp[(root + i) % 12] for i in intervals)
        # Penalise by scale size so a 7-note scale does not automatically beat
        # a 5-note one just by covering more bins.
        score = inside - 0.045 * len(intervals)
        if score > best_score:
            best_name, best_score = name, score
    return best_name


# ---------------------------------------------------------------------------
# Chord recognition
# ---------------------------------------------------------------------------


def _centre_normalize(matrix: np.ndarray, axis: int = 0) -> np.ndarray:
    """Mean-centre then L2-normalise along *axis*."""
    centred = matrix - matrix.mean(axis=axis, keepdims=True)
    norms = np.linalg.norm(centred, axis=axis, keepdims=True)
    return centred / np.maximum(norms, 1e-9)


def _chord_scores(chroma: np.ndarray, vocabulary: tuple[str, ...]) -> tuple[np.ndarray, list]:
    """Correlation of every frame with every (root, quality) template.

    Both sides are mean-centred, which makes this a Pearson correlation rather
    than a plain cosine similarity. That distinction is load-bearing.

    A plain cosine similarity rewards any template that overlaps the *flat*
    component of a chroma frame, and smeared frames — during a filter sweep, a
    dense drop, or a reverb tail — are mostly flat component. The densest
    template in the vocabulary therefore wins those passages no matter what is
    being played, and because the decoder is reluctant to change chord, one
    wrong label can then hold for tens of bars and poison the key estimate
    that is derived from chord durations.

    Mean-centring removes the flat component from both sides, so an
    uninformative frame scores near zero against everything and the decoder
    simply holds the previous chord — which is both musically sensible and
    honest about the lack of evidence.
    """
    labels: list[tuple[int, str]] = []
    templates = []
    priors = []
    for quality in vocabulary:
        base = CHORD_TEMPLATES[quality]
        prior = CHORD_PRIORS.get(quality, -0.05)
        for root in range(12):
            templates.append(np.roll(base, root))
            labels.append((root, quality))
            priors.append(prior)

    matrix = _centre_normalize(np.stack(templates), axis=1)  # (n_chords, 12)
    frames = _centre_normalize(chroma, axis=0)  # (12, n_frames)

    scores = matrix @ frames  # (n_chords, n_frames)
    scores = scores + np.asarray(priors, dtype=np.float64)[:, None]
    return scores, labels


def _viterbi_smooth(
    scores: np.ndarray, *, change_penalty: float = 2.2, emission_weight: float = 12.0
) -> np.ndarray:
    """Viterbi decode with an explicit chord-change cost.

    Frame-wise argmax produces a label that flickers between a triad and its
    relative every other frame, so some smoothing is essential. But the
    smoothing strength has to be expressed in the *same units* as the evidence,
    otherwise it is impossible to reason about.

    Here the cost of changing chord is ``change_penalty`` and the benefit of a
    better-fitting template is ``emission_weight`` times the cosine-similarity
    gap. A chord changes when the new template fits better by more than
    ``change_penalty / emission_weight`` — about 0.18 of cosine similarity at
    the defaults, which is a real difference and not noise.

    Expressing this as a transition *probability* instead is the trap: a
    plausible-looking 0.92 self-transition over a 200-state vocabulary implies
    a change cost of nearly 8 log units, which no realistic emission gap can
    ever overcome, and every chord in the track collapses into one.
    """
    n_states, n_frames = scores.shape
    if n_frames == 0:
        return np.array([], dtype=int)

    emission = scores * emission_weight

    delta = emission[:, 0].copy()
    backpointers = np.zeros((n_states, n_frames), dtype=np.int32)

    for t in range(1, n_frames):
        best_prev = int(np.argmax(delta))
        move_value = delta[best_prev] - change_penalty
        take_stay = delta >= move_value
        backpointers[:, t] = np.where(take_stay, np.arange(n_states), best_prev)
        delta = np.where(take_stay, delta, move_value) + emission[:, t]
        delta -= delta.max()  # keep the numbers bounded

    path = np.zeros(n_frames, dtype=int)
    path[-1] = int(np.argmax(delta))
    for t in range(n_frames - 1, 0, -1):
        path[t - 1] = backpointers[path[t], t]
    return path


def detect_chords(
    chroma: np.ndarray,
    times: np.ndarray,
    *,
    vocabulary: str = "extended",
    bass_chroma: np.ndarray | None = None,
    min_duration: float = 0.20,
) -> list[Chord]:
    """Recognise chords from beat-synchronous *chroma*.

    *times* holds the start time of each chroma column plus a final end time,
    so ``len(times) == chroma.shape[1] + 1``.
    """
    if chroma.shape[1] == 0 or times.size < 2:
        return []

    vocab = VOCABULARIES.get(vocabulary, VOCABULARIES["extended"])
    scores, labels = _chord_scores(chroma, vocab)
    path = _viterbi_smooth(scores)

    chords: list[Chord] = []
    for index in range(path.size):
        root, quality = labels[path[index]]
        start = float(times[index])
        end = float(times[min(index + 1, times.size - 1)])
        confidence = float(np.clip((scores[path[index], index] + 1.0) / 2.0, 0.0, 1.0))

        # Slash-chord bass note. Only claimed when the bass stem gives an
        # unambiguous answer: a weak or evenly spread bass chroma — which is
        # what an empty or badly separated bass stem produces — would
        # otherwise decorate every chord with a meaningless inversion.
        bass = None
        if bass_chroma is not None and index < bass_chroma.shape[1]:
            column = bass_chroma[:, index]
            ordered = np.sort(column)[::-1]
            if ordered[0] > 1e-6 and ordered[0] > ordered[1] * 1.6:
                bass = int(np.argmax(column))

        if chords and chords[-1].root == root and chords[-1].quality == quality:
            # Merge with the previous chord rather than emitting a run.
            previous = chords[-1]
            previous.duration = end - previous.time
            previous.confidence = max(previous.confidence, confidence)
        else:
            chords.append(
                Chord(
                    time=start,
                    duration=max(end - start, 1e-3),
                    root=root,
                    quality=quality,
                    confidence=confidence,
                    bass=bass,
                )
            )

    # Drop chords too short to be real, folding their time into the neighbour.
    cleaned: list[Chord] = []
    for chord in chords:
        if chord.duration < min_duration and cleaned:
            cleaned[-1].duration = chord.end - cleaned[-1].time
        else:
            cleaned.append(chord)
    return cleaned


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def analyze_tonal(
    y: np.ndarray,
    sr: int,
    *,
    beats: np.ndarray | None = None,
    downbeats: np.ndarray | None = None,
    bass_stem: np.ndarray | None = None,
    vocabulary: str = "extended",
    detect_changes: bool = True,
) -> TonalAnalysis:
    """Full tonal analysis of mono audio *y*."""
    reference_hz, cents = estimate_tuning(y, sr)
    chroma = compute_chroma(y, sr, tuning_offset=cents, hop=CHROMA_HOP)

    bass_chroma_full = None
    if bass_stem is not None and bass_stem.size:
        try:
            bass_chroma_full = compute_chroma(
                bass_stem, sr, tuning_offset=cents, hop=CHROMA_HOP, harmonic_only=False
            )
        except Exception as exc:
            log.debug("bass chroma failed: %s", exc)

    # ---- chords ----------------------------------------------------------
    # Aggregate at the half-bar. Bar-level is too coarse for progressions that
    # move twice a bar, and beat-level is noisy; the Viterbi merges repeated
    # labels anyway, so the finer unit costs nothing when the chord holds.
    boundaries: np.ndarray | None = None
    if downbeats is not None and downbeats.size >= 3:
        boundaries = _subdivide(downbeats, 2)
    elif beats is not None and beats.size >= 4:
        boundaries = beats

    if boundaries is not None and boundaries.size >= 3:
        synced = beat_synchronous(chroma, boundaries, sr, hop=CHROMA_HOP)
        bass_synced = (
            beat_synchronous(bass_chroma_full, boundaries, sr, hop=CHROMA_HOP)
            if bass_chroma_full is not None
            else None
        )
        times = boundaries
    else:
        synced = chroma
        bass_synced = bass_chroma_full
        times = np.arange(chroma.shape[1] + 1) * CHROMA_HOP / sr

    chords = detect_chords(synced, times, vocabulary=vocabulary, bass_chroma=bass_synced)

    # ---- key, informed by the chords -------------------------------------
    pcp = chroma.mean(axis=1)
    if bass_chroma_full is not None and bass_chroma_full.size:
        bass_pcp = bass_chroma_full.mean(axis=1)
        bass_pcp = bass_pcp / max(bass_pcp.sum(), 1e-9)
        pcp = 0.75 * (pcp / max(pcp.sum(), 1e-9)) + 0.25 * bass_pcp
    distribution = pcp / max(pcp.sum(), 1e-9)

    ranked = _correlate_profiles(distribution)
    ranked, key_note = refine_key_with_chords(ranked, chords)

    root, mode, best = ranked[0]
    runner_up = ranked[1][2] if len(ranked) > 1 else 0.0
    margin = (best - runner_up) / max(abs(best), 1e-9)
    confidence = float(np.clip(0.35 + margin * 2.5, 0.05, 0.97))
    alternatives = [
        (f"{PITCH_CLASSES[r]} {m}", float(np.clip(s / max(best, 1e-9), 0.0, 1.0)))
        for r, m, s in ranked[1:5]
    ]

    changes = detect_key_changes(chroma, sr, hop=CHROMA_HOP) if detect_changes else []
    conformity = scale_conformity(chroma, root, mode)
    mode_name = name_mode(chroma, root)

    analysis = TonalAnalysis(
        key=Estimate(
            value=(root, mode),
            confidence=confidence,
            method="multi_profile+chord_function",
            alternatives=[(name, score) for name, score in alternatives],
            notes=(
                f"{len(KEY_PROFILES)} profile sets combined; {key_note}; "
                f"scale conformity {conformity:.0%}; mode reads as {mode_name}"
            ),
        ),
        chroma=chroma,
        chroma_mean=chroma.mean(axis=1),
        chords=chords,
        key_changes=changes,
        tuning_hz=reference_hz,
        tuning_cents_offset=cents,
        scale_conformity=conformity,
        mode_name=mode_name,
        pitch_class_distribution=distribution,
    )
    log.info(
        "tonal: %s (%s) / %s, tuning %.1f Hz, %d chords, conformity %.0f%%",
        analysis.key_name,
        analysis.key.confidence_label,
        analysis.camelot,
        reference_hz,
        len(chords),
        conformity * 100,
    )
    return analysis
