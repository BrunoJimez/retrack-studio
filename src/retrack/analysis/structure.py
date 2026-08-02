"""Arrangement segmentation: where the sections are and what they do.

This is the module that turns "an audio file" into "8 bars intro, 8 bars
build, 16 bars drop, ..." — the thing a producer actually wants to see, and
the backbone of both the arrangement view and the learn-mode lesson plan.

Approach
--------
1. **Bar-synchronous feature matrix.** Chroma (what harmony), MFCC (what
   timbre), band energies (what layers), all aggregated per bar. Working per
   bar rather than per frame is not just an optimisation: in this repertoire
   sections change *on* bar lines, so a per-frame boundary is noise.
2. **Self-similarity matrix + Foote novelty.** Correlating a checkerboard
   kernel along the SSM diagonal peaks where the material changes.
   (Foote, "Automatic audio segmentation using a measure of audio novelty",
   ICME 2000.)
3. **Structural prior.** Electronic music is built in powers of two. Boundary
   candidates are scored with a bonus for landing on 4/8/16-bar multiples from
   the first downbeat, which cleans up almost all the off-by-one-bar errors
   that a purely signal-driven method makes.
4. **Repetition clustering.** Segments are clustered on their mean features so
   the second chorus is recognised as the same material as the first. This is
   what drives the "you already learned this part" logic in learn mode.
5. **Functional labelling.** Heuristics over energy, layer activity, position
   and duration assign intro/build/drop/breakdown/outro. Deliberately
   rule-based and inspectable rather than a black box, because the user needs
   to be able to disagree and correct it.
"""

from __future__ import annotations

import numpy as np

from retrack.analysis.features import Segment, StructureAnalysis
from retrack.audio.dsp import STANDARD_BANDS, smooth
from retrack.logging_setup import get_logger

log = get_logger(__name__)

HOP = 512


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def bar_features(
    y: np.ndarray, sr: int, boundaries: np.ndarray, *, hop: int = HOP
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Aggregate a feature vector per interval of *boundaries*.

    Returns ``(matrix, extras)`` where *matrix* is ``(n_units, n_features)``
    L2-normalised, and *extras* carries the raw per-unit energy, brightness
    and band profile that the labelling stage needs.
    """
    import librosa

    if boundaries.size < 3:
        boundaries = np.array([0.0, y.size / sr])

    spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(spec**2), n_mfcc=20)
    chroma = librosa.feature.chroma_stft(S=spec, sr=sr)

    band_index = {
        name: (freqs >= low) & (freqs < high) for name, low, high in STANDARD_BANDS
    }

    edges = np.clip((boundaries * sr / hop).astype(int), 0, spec.shape[1] - 1)
    n_units = max(1, edges.size - 1)

    rows = []
    energy = np.zeros(n_units)
    brightness = np.zeros(n_units)
    bands = np.zeros((len(STANDARD_BANDS), n_units))
    flatness = np.zeros(n_units)

    for i in range(n_units):
        a = edges[i]
        b = max(a + 1, edges[min(i + 1, edges.size - 1)])
        window = spec[:, a:b]
        if window.size == 0:
            window = spec[:, a : a + 1]

        magnitude = window.mean(axis=1)
        total = max(magnitude.sum(), 1e-9)

        energy[i] = float(np.sqrt(np.mean(window**2)))
        brightness[i] = float((freqs * magnitude).sum() / total)
        for j, (name, _, _) in enumerate(STANDARD_BANDS):
            bands[j, i] = float(magnitude[band_index[name]].sum() / total)
        geometric = np.exp(np.mean(np.log(np.maximum(magnitude, 1e-12))))
        flatness[i] = float(geometric / max(magnitude.mean(), 1e-12))

        rows.append(
            np.concatenate([
                mfcc[:, a:b].mean(axis=1),
                chroma[:, a:b].mean(axis=1),
                bands[:, i],
            ])
        )

    matrix = np.stack(rows)
    # Standardise each feature dimension so MFCC magnitudes do not swamp the
    # chroma and band ratios, which live on much smaller scales.
    matrix = (matrix - matrix.mean(axis=0)) / np.maximum(matrix.std(axis=0), 1e-9)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-9)

    extras = {
        "energy": energy,
        "brightness": brightness,
        "bands": bands,
        "flatness": flatness,
    }
    return matrix.astype(np.float32), extras


# ---------------------------------------------------------------------------
# Novelty
# ---------------------------------------------------------------------------


def self_similarity(matrix: np.ndarray) -> np.ndarray:
    """Cosine self-similarity matrix of the bar features."""
    if matrix.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    return (matrix @ matrix.T).astype(np.float32)


def _checkerboard(size: int) -> np.ndarray:
    """Gaussian-tapered checkerboard kernel (Foote)."""
    grid = np.arange(-size, size + 1)
    x, y = np.meshgrid(grid, grid)
    sign = np.sign(x) * np.sign(y)
    taper = np.exp(-0.5 * (x**2 + y**2) / (size / 2.0) ** 2)
    kernel = sign * taper
    return kernel / np.abs(kernel).sum()


def novelty_curve(ssm: np.ndarray, kernel_size: int = 8) -> np.ndarray:
    """Slide a checkerboard kernel along the SSM diagonal."""
    n = ssm.shape[0]
    if n < 4:
        return np.zeros(n, dtype=np.float32)
    size = max(2, min(kernel_size, n // 3))
    kernel = _checkerboard(size)
    padded = np.pad(ssm, size, mode="edge")

    novelty = np.zeros(n, dtype=np.float64)
    span = 2 * size + 1
    for i in range(n):
        block = padded[i : i + span, i : i + span]
        novelty[i] = float((block * kernel).sum())

    novelty = np.maximum(novelty, 0.0)
    peak = novelty.max()
    if peak > 1e-9:
        novelty /= peak
    return smooth(novelty.astype(np.float32), 3)


# ---------------------------------------------------------------------------
# Boundaries
# ---------------------------------------------------------------------------


def _phrase_prior(n_units: int, *, periods: tuple[int, ...] = (16, 8, 4)) -> np.ndarray:
    """Bonus for bar indices that sit on a musically plausible phrase line.

    Dance music is built from 4-, 8- and 16-bar phrases with near-total
    regularity. Encoding that as a prior is the cheapest large accuracy win
    available here: a boundary detected at bar 15 is almost certainly bar 16.
    """
    prior = np.zeros(n_units, dtype=np.float64)
    for weight, period in zip((1.0, 0.6, 0.3), periods, strict=False):
        for index in range(0, n_units, period):
            prior[index] = max(prior[index], weight)
    return prior


def find_boundaries(
    novelty: np.ndarray,
    *,
    min_bars: int = 4,
    prior_strength: float = 0.45,
) -> np.ndarray:
    """Pick section boundaries as bar indices, always including 0."""
    n = novelty.size
    if n < min_bars * 2:
        return np.array([0], dtype=int)

    from scipy.signal import find_peaks

    prior = _phrase_prior(n)
    score = novelty + prior_strength * prior

    threshold = float(np.percentile(score, 62))
    peaks, _ = find_peaks(score, height=threshold, distance=min_bars)

    candidates = sorted({0, *peaks.tolist()})

    # Snap each boundary to the nearest strong phrase line within ±2 bars.
    snapped: list[int] = []
    for index in candidates:
        if index == 0:
            snapped.append(0)
            continue
        window = range(max(0, index - 2), min(n, index + 3))
        best = max(window, key=lambda i: (prior[i], -abs(i - index)))
        snapped.append(best if prior[best] > 0 else index)

    # De-duplicate and enforce the minimum section length.
    result: list[int] = []
    for index in sorted(set(snapped)):
        if not result or index - result[-1] >= min_bars:
            result.append(index)
    return np.array(result, dtype=int)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def cluster_segments(
    matrix: np.ndarray, boundaries: np.ndarray, n_units: int, threshold: float = 0.72
) -> list[str]:
    """Assign a letter to each segment; identical material shares a letter.

    Simple agglomerative assignment against cluster centroids. A hierarchical
    method would be more principled, but this repertoire has few, very
    distinct sections and the greedy version is both adequate and explainable.
    """
    if boundaries.size == 0:
        return []

    means = []
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < boundaries.size else n_units
        block = matrix[start:end]
        means.append(block.mean(axis=0) if block.size else np.zeros(matrix.shape[1]))

    letters: list[str] = []
    centroids: list[np.ndarray] = []
    counts: list[int] = []

    for vector in means:
        norm = np.linalg.norm(vector)
        unit = vector / max(norm, 1e-9)
        best_index, best_score = -1, -np.inf
        for index, centroid in enumerate(centroids):
            score = float(unit @ (centroid / max(np.linalg.norm(centroid), 1e-9)))
            if score > best_score:
                best_index, best_score = index, score

        if best_index >= 0 and best_score >= threshold:
            # Running mean keeps the centroid representative as it absorbs members.
            counts[best_index] += 1
            centroids[best_index] += (unit - centroids[best_index]) / counts[best_index]
            letters.append(chr(ord("A") + best_index))
        else:
            centroids.append(unit.copy())
            counts.append(1)
            letters.append(chr(ord("A") + len(centroids) - 1))

    return letters


# ---------------------------------------------------------------------------
# Functional labelling
# ---------------------------------------------------------------------------


def label_segments(
    starts: np.ndarray,
    lengths: np.ndarray,
    energy: np.ndarray,
    brightness: np.ndarray,
    bands: np.ndarray,
    n_units: int,
    *,
    has_vocals: bool = False,
) -> list[str]:
    """Assign a functional label to each segment.

    The cues, in rough order of importance:

    * **Position** — the first section is an intro, the last an outro.
    * **Relative energy** — drops sit at the top, breakdowns at the bottom.
    * **Energy slope** — a build-up rises monotonically into the next section.
    * **Low-end presence** — the single most reliable marker in dance music is
      whether the kick and sub are running. A breakdown is defined by their
      absence far more than by overall level.
    """
    n_segments = starts.size
    if n_segments == 0:
        return []

    # Mean energy and low-end share per segment.
    seg_energy = np.zeros(n_segments)
    seg_low = np.zeros(n_segments)
    seg_bright = np.zeros(n_segments)
    seg_slope = np.zeros(n_segments)

    low_bands = bands[0] + bands[1]  # sub + bass
    for i in range(n_segments):
        a = starts[i]
        b = min(n_units, a + lengths[i])
        if b <= a:
            b = a + 1
        seg_energy[i] = float(np.mean(energy[a:b]))
        seg_low[i] = float(np.mean(low_bands[a:b]))
        seg_bright[i] = float(np.mean(brightness[a:b]))
        if b - a >= 3:
            slope = np.polyfit(np.arange(b - a), energy[a:b], 1)[0]
            seg_slope[i] = float(slope / max(np.mean(energy[a:b]), 1e-9))

    peak_energy = max(seg_energy.max(), 1e-9)
    relative = seg_energy / peak_energy
    median_low = float(np.median(seg_low)) if seg_low.size else 0.0

    # A section is a build-up if the section after it is a peak and this one
    # sits clearly below it. Energy *slope* alone misses the common case where
    # the build holds a flat level and rises only in filter cutoff or in the
    # snare roll's density, neither of which moves broadband RMS much.
    leads_into_peak = np.zeros(n_segments, dtype=bool)
    for i in range(n_segments - 1):
        if relative[i + 1] >= 0.88 and relative[i] < relative[i + 1] * 0.94:
            leads_into_peak[i] = True

    labels: list[str] = []
    for i in range(n_segments):
        is_first = i == 0
        is_last = i == n_segments - 1
        rel = relative[i]
        low_present = seg_low[i] >= median_low * 0.72
        rising = seg_slope[i] > 0.045
        next_rel = relative[i + 1] if i + 1 < n_segments else 0.0

        if is_first and rel < 0.85:
            label = "intro"
        elif is_last and rel < 0.9:
            label = "outro"
        elif leads_into_peak[i] or (rising and next_rel > rel * 1.08):
            label = "buildup"
        elif not low_present and rel < 0.8:
            label = "breakdown"
        elif rel >= 0.93:
            label = "drop"
        elif rel >= 0.78:
            label = "chorus" if has_vocals else "drop"
        elif rel >= 0.55:
            label = "verse" if has_vocals else "inst"
        else:
            label = "break"
        labels.append(label)

    # A track normally has exactly one "main" drop; demote weaker ones so the
    # label carries information.
    drop_indices = [i for i, label in enumerate(labels) if label == "drop"]
    if len(drop_indices) > 3:
        ranked = sorted(drop_indices, key=lambda i: relative[i], reverse=True)
        for i in ranked[3:]:
            labels[i] = "inst"

    return labels


# ---------------------------------------------------------------------------
# Mix points
# ---------------------------------------------------------------------------


def find_mix_points(
    segments: list[Segment], bar_duration: float
) -> tuple[list[float], list[float]]:
    """Where a DJ can bring this track in, and where to take it out.

    Mix-in wants a section with a steady beat but no dominant melodic hook —
    an intro or a percussive break. Mix-out wants the point *before* energy
    collapses, so the outgoing track leaves on a phrase line.
    """
    mix_in: list[float] = []
    mix_out: list[float] = []
    for i, segment in enumerate(segments):
        if segment.label in ("intro", "break", "inst", "breakdown"):
            mix_in.append(segment.start)
        if segment.label in ("outro", "break", "breakdown"):
            mix_out.append(segment.start)
        # The bar before a drop is the classic swap point.
        if segment.label == "drop" and i > 0:
            mix_out.append(max(0.0, segment.start - 8 * bar_duration))
    if not mix_in and segments:
        mix_in.append(segments[0].start)
    if not mix_out and segments:
        mix_out.append(segments[-1].start)
    return sorted(set(mix_in)), sorted(set(mix_out))


def describe_form(segments: list[Segment]) -> str:
    """Human-readable arrangement, e.g. "8 intro | 8 buildup | 16 drop"."""
    parts = []
    for segment in segments:
        bars = segment.bar_length or max(1, round(segment.duration))
        parts.append(f"{bars} {segment.label}")
    return "  |  ".join(parts)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def analyze_structure(
    y: np.ndarray,
    sr: int,
    *,
    downbeats: np.ndarray | None = None,
    beats: np.ndarray | None = None,
    bar_duration: float = 2.0,
    min_segment_bars: int = 4,
    has_vocals: bool = False,
    stem_activity: dict[str, list[tuple[float, float]]] | None = None,
) -> StructureAnalysis:
    """Segment the arrangement of mono audio *y*."""
    duration = y.size / sr

    if downbeats is not None and downbeats.size >= 4:
        boundaries = np.append(downbeats, duration)
        unit_is_bar = True
    elif beats is not None and beats.size >= 8:
        boundaries = np.append(beats[::4], duration)
        unit_is_bar = True
    else:
        step = max(bar_duration, 1.0)
        boundaries = np.append(np.arange(0.0, duration, step), duration)
        unit_is_bar = False

    matrix, extras = bar_features(y, sr, boundaries)
    n_units = matrix.shape[0]
    if n_units < 2:
        segment = Segment(0.0, duration, "inst", 0.2, "A", 1, n_units)
        return StructureAnalysis(segments=[segment], form=describe_form([segment]))

    ssm = self_similarity(matrix)
    novelty = novelty_curve(ssm, kernel_size=max(4, min(12, n_units // 8)))
    starts = find_boundaries(novelty, min_bars=min_segment_bars)

    lengths = np.diff(np.append(starts, n_units))
    letters = cluster_segments(matrix, starts, n_units)
    labels = label_segments(
        starts, lengths, extras["energy"], extras["brightness"], extras["bands"],
        n_units, has_vocals=has_vocals,
    )

    energy_norm = extras["energy"] / max(extras["energy"].max(), 1e-9)

    segments: list[Segment] = []
    for i, start_unit in enumerate(starts):
        end_unit = min(n_units, start_unit + lengths[i])
        start_time = float(boundaries[min(start_unit, boundaries.size - 1)])
        end_time = float(boundaries[min(end_unit, boundaries.size - 1)])
        if end_time <= start_time:
            end_time = min(duration, start_time + bar_duration)

        active: list[str] = []
        if stem_activity:
            for name, regions in stem_activity.items():
                overlap = sum(
                    max(0.0, min(end_time, b) - max(start_time, a)) for a, b in regions
                )
                if overlap > (end_time - start_time) * 0.35:
                    active.append(name)

        segments.append(
            Segment(
                start=start_time,
                end=end_time,
                label=labels[i],
                confidence=float(np.clip(0.35 + novelty[start_unit] * 0.6, 0.1, 0.95)),
                cluster=letters[i],
                start_bar=int(start_unit) + 1 if unit_is_bar else 1,
                bar_length=int(lengths[i]) if unit_is_bar else 0,
                energy=(
                    float(np.mean(energy_norm[start_unit:end_unit]))
                    if end_unit > start_unit
                    else 0.0
                ),
                brightness=(
                    float(np.mean(extras["brightness"][start_unit:end_unit]))
                    if end_unit > start_unit
                    else 0.0
                ),
                active_stems=active,
            )
        )

    repetitions: dict[str, list[int]] = {}
    for index, segment in enumerate(segments):
        repetitions.setdefault(segment.cluster, []).append(index)

    mix_in, mix_out = find_mix_points(segments, bar_duration)

    main_drop = None
    drops = [s for s in segments if s.label == "drop"]
    if drops:
        main_drop = max(drops, key=lambda s: s.energy).start
    elif len(segments) > 1:
        jumps = [
            (segments[i].energy - segments[i - 1].energy, segments[i].start)
            for i in range(1, len(segments))
        ]
        best = max(jumps, key=lambda item: item[0])
        if best[0] > 0.15:
            main_drop = best[1]

    analysis = StructureAnalysis(
        segments=segments,
        energy_curve=energy_norm.astype(np.float32),
        energy_times=np.asarray(boundaries[:n_units], dtype=np.float32),
        novelty=novelty,
        form=describe_form(segments),
        repetitions=repetitions,
        mix_in_points=mix_in,
        mix_out_points=mix_out,
        main_drop_time=main_drop,
    )
    log.info("structure: %d sections — %s", len(segments), analysis.form)
    return analysis
