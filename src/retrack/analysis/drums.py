"""Drum transcription: what was hit, when, and how hard.

Given the drum stem (or the full mix when separation is unavailable), this
recovers the individual hits, classifies them into kick / snare / clap / hats /
toms / cymbals, quantises them against the bar grid and extracts the one-bar
pattern that the arrangement view and the MIDI exporter both consume.

Classification approach
-----------------------
Rather than a trained classifier — which would need weights, a download and a
licence — RETRACK uses a **feature-space prototype matcher**. Each drum class
is described by a small set of physically motivated features: where its energy
sits in the spectrum, how fast it decays, how noisy versus tonal it is. Those
properties follow from how the instruments work and are stable across kits and
genres, which is exactly the robustness a trained model struggles to get
without a large dataset.

The prototypes are then *adapted to the track*: after a first pass, the
observed clusters are used to re-centre the templates, so a track with an
unusually high-tuned kick still classifies consistently.

Accuracy expectations
---------------------
This module is only as good as its input. Given a clean drum stem from
Demucs, kick/snare/clap/hat classification is reliable and the extracted
pattern is usually directly usable. Given the built-in spectral separator's
output — or a full mix — kick and hi-hat placement remain dependable, but
bass harmonics and cymbal bleed produce a meaningful rate of spurious
mid-band hits, and the finer distinctions (snare vs clap, ride vs crash)
should be treated as suggestions. The reports and the UI label these results
with their confidence for exactly this reason; nothing downstream assumes
they are ground truth.
"""

from __future__ import annotations

import numpy as np

from retrack.analysis.features import DrumAnalysis, DrumHit
from retrack.logging_setup import get_logger

log = get_logger(__name__)

HOP = 512


# ---------------------------------------------------------------------------
# Hit features
# ---------------------------------------------------------------------------

#: Analysis window after each onset, in seconds. Long enough to measure decay,
#: short enough not to run into the next 16th at 174 BPM (86 ms).
_WINDOW_S = 0.085
_TAIL_S = 0.25


def hit_features(y: np.ndarray, sr: int, times: np.ndarray) -> np.ndarray:
    """Extract a feature vector per onset. Returns ``(n_hits, n_features)``.

    Features, in order:
        0 spectral centroid (log Hz, normalised)
        1 fraction of energy below 120 Hz
        2 fraction of energy 120-1000 Hz
        3 fraction of energy 1-5 kHz
        4 fraction of energy above 5 kHz
        5 spectral flatness (noisy vs tonal)
        6 decay rate (how fast the energy falls in the tail)
        7 attack sharpness
        8 peak level (dB, normalised)
    """
    n_features = 9
    if times.size == 0:
        return np.zeros((0, n_features), dtype=np.float32)

    window = int(_WINDOW_S * sr)
    tail = int(_TAIL_S * sr)
    features = np.zeros((times.size, n_features), dtype=np.float64)

    n_fft = 1024
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bands = (
        freqs < 120.0,
        (freqs >= 120.0) & (freqs < 1000.0),
        (freqs >= 1000.0) & (freqs < 5000.0),
        freqs >= 5000.0,
    )
    hann = np.hanning(n_fft)

    for i, t in enumerate(times):
        start = int(t * sr)
        if start >= y.size:
            continue
        segment = y[start : min(y.size, start + window)]
        if segment.size < 32:
            continue

        block = np.zeros(n_fft, dtype=np.float64)
        take = min(n_fft, segment.size)
        block[:take] = segment[:take]
        spectrum = np.abs(np.fft.rfft(block * hann))
        total = max(spectrum.sum(), 1e-12)

        features[i, 0] = float((freqs * spectrum).sum() / total)
        for b, mask in enumerate(bands):
            features[i, 1 + b] = float(spectrum[mask].sum() / total)

        geometric = np.exp(np.mean(np.log(np.maximum(spectrum, 1e-12))))
        features[i, 5] = float(geometric / max(spectrum.mean(), 1e-12))

        # Decay: ratio of energy in the second half of the tail to the first.
        tail_segment = y[start : min(y.size, start + tail)]
        if tail_segment.size > 64:
            half = tail_segment.size // 2
            early = float(np.sqrt(np.mean(tail_segment[:half] ** 2)))
            late = float(np.sqrt(np.mean(tail_segment[half:] ** 2)))
            features[i, 6] = float(np.clip(late / max(early, 1e-9), 0.0, 2.0))

        # Attack: how much of the window's energy is in its first 5 ms.
        sharp = int(0.005 * sr)
        if segment.size > sharp:
            attack = float(np.sqrt(np.mean(segment[:sharp] ** 2)))
            overall = float(np.sqrt(np.mean(segment**2)))
            features[i, 7] = float(np.clip(attack / max(overall, 1e-9), 0.0, 3.0))

        features[i, 8] = float(np.max(np.abs(segment)))

    # Normalise the centroid to log-space 0-1 over the audible range.
    features[:, 0] = np.clip(
        (np.log2(np.maximum(features[:, 0], 20.0)) - np.log2(20.0)) / 10.0, 0.0, 1.0
    )
    peak = features[:, 8].max()
    if peak > 1e-9:
        features[:, 8] /= peak
    return features.astype(np.float32)


# ---------------------------------------------------------------------------
# Prototypes
# ---------------------------------------------------------------------------

#: Per-feature weights in the distance metric.
#:
#: Chosen from the between-class spread reported by
#: ``tools/calibrate_drum_prototypes.py``, then adjusted for how much each
#: feature can be trusted when hits *overlap*, which they always do in a real
#: mix. Attack sharpness separates the classes best in isolation but degrades
#: badly when another instrument starts within the same 5 ms window, so it is
#: weighted below what the raw spread would suggest. Peak level is excluded
#: entirely: it measures how hard something was hit, not what was hit.
_WEIGHTS: tuple[float, ...] = (
    #  cent  <120  .12-1k  1-5k   >5k   flat  decay  attack  peak
    1.0,  2.0,  1.5,  1.2,  1.8,  1.3,  1.2,  0.8,  0.0,
)

#: ``name -> prototype vector`` in the normalised space of :func:`hit_features`.
#:
#: These are **measured**, not hand-written — see
#: ``tools/calibrate_drum_prototypes.py``, which synthesises reference
#: one-shots and runs them through the real extractor. Writing them by hand
#: put the kick's spectral centroid at 0.13 when the true value is 0.69, with
#: the result that every kick in a four-on-the-floor track was classified as a
#: tom. Re-run the calibration tool whenever ``hit_features`` changes.
#:
#: Prototypes come from isolated hits while real input is a mixture, so the
#: absolute values will not match exactly on a dense track. The adaptation
#: pass in :func:`classify_hits` closes most of that gap by re-centring each
#: prototype on the hits it actually captured.
_PROTOTYPES: dict[str, tuple[float, ...]] = {
    #              cent   <120  .12-1k  1-5k    >5k   flat   decay  attack  peak
    "kick":       (0.687, 0.432, 0.386, 0.030, 0.152, 0.184, 0.570, 1.070, 1.0),
    "snare":      (0.901, 0.002, 0.126, 0.162, 0.709, 0.791, 0.192, 1.605, 1.0),
    "clap":       (0.917, 0.000, 0.022, 0.183, 0.794, 0.824, 0.259, 1.715, 1.0),
    "rimshot":    (0.864, 0.000, 0.335, 0.107, 0.557, 0.580, 0.000, 3.000, 1.0),
    "closed_hat": (0.869, 0.000, 0.044, 0.339, 0.617, 0.059, 0.000, 2.732, 1.0),
    "open_hat":   (0.868, 0.000, 0.044, 0.338, 0.618, 0.042, 0.248, 1.473, 1.0),
    "ride":       (0.912, 0.000, 0.042, 0.180, 0.779, 0.757, 0.566, 1.169, 1.0),
    "crash":      (0.911, 0.000, 0.039, 0.186, 0.775, 0.780, 0.807, 1.025, 1.0),
    "low_tom":    (0.571, 0.375, 0.544, 0.015, 0.066, 0.079, 0.661, 1.055, 1.0),
    "mid_tom":    (0.583, 0.009, 0.909, 0.015, 0.067, 0.080, 0.596, 1.135, 1.0),
    "shaker":     (0.933, 0.000, 0.004, 0.103, 0.893, 0.739, 0.000, 2.417, 1.0),
}

#: Distance above which a hit is labelled "perc" instead of a named class.
#:
#: "perc" is deliberately *not* one of the prototypes above. A catch-all
#: prototype with low feature weights has small weighted distance to
#: everything, so it wins every comparison and swallows the whole kit — the
#: classifier reports one class for the entire track and looks broken. A
#: fallback has to be a threshold on the winning distance, not a competitor
#: in the same argmin.
_UNKNOWN_DISTANCE = 1.35


def classify_hits(
    features: np.ndarray,
    *,
    adapt: bool = True,
    allowed: tuple[str, ...] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Assign a drum class to each hit. Returns ``(labels, confidences)``.

    *allowed* restricts which classes may be assigned — used by the
    band-limited detection path so that, for example, only kick and low tom
    compete for an event found below 160 Hz.
    """
    if features.shape[0] == 0:
        return [], np.array([])

    names = [n for n in _PROTOTYPES if allowed is None or n in allowed]
    if not names:
        names = list(_PROTOTYPES)
    prototypes = np.array([_PROTOTYPES[n] for n in names], dtype=np.float64)
    weights = np.asarray(_WEIGHTS, dtype=np.float64)[None, None, :]

    def assign(protos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Weighted Euclidean distance to each prototype.
        diff = features[:, None, :] - protos[None, :, :]
        distance = np.sqrt(np.sum((diff * weights) ** 2, axis=2))
        best = np.argmin(distance, axis=1)
        # Confidence from the margin between the best and second-best class.
        ordered = np.sort(distance, axis=1)
        margin = (ordered[:, 1] - ordered[:, 0]) / np.maximum(ordered[:, 1], 1e-9)
        return best, np.clip(0.3 + margin * 1.8, 0.05, 0.97), ordered[:, 0]

    best, confidence, closest = assign(prototypes)

    if adapt and features.shape[0] >= 12:
        # Re-centre each prototype on the hits assigned to it, but only move
        # part of the way: a full move would let a mislabelled cluster capture
        # the class entirely. This makes the classifier track an unusual kit
        # without letting it drift into nonsense.
        adapted = prototypes.copy()
        for index in range(len(names)):
            members = features[best == index]
            if members.shape[0] >= 4:
                adapted[index] = 0.55 * prototypes[index] + 0.45 * members.mean(axis=0)
        best, confidence, closest = assign(adapted)

    labels = [
        "perc" if closest[i] > _UNKNOWN_DISTANCE else names[best[i]]
        for i in range(features.shape[0])
    ]
    confidence = np.where(closest > _UNKNOWN_DISTANCE, confidence * 0.5, confidence)
    return labels, confidence


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------


def extract_patterns(
    hits: list[DrumHit],
    downbeats: np.ndarray,
    bar_duration: float,
    *,
    steps_per_bar: int = 16,
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Fold every bar onto one, giving the average pattern per drum class.

    Returns ``(patterns, humanisation_ms)``. A step's value is the mean
    velocity of hits that landed there, so a pattern with a soft ghost note on
    the "e" shows up as a low but non-zero value rather than a binary 1.
    """
    patterns: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    deviations: dict[str, list[float]] = {}

    if bar_duration <= 0:
        return {}, {}
    step_duration = bar_duration / steps_per_bar

    for hit in hits:
        if downbeats.size:
            bar_index = int(np.searchsorted(downbeats, hit.time, side="right") - 1)
            bar_index = max(0, min(bar_index, downbeats.size - 1))
            bar_start = float(downbeats[bar_index])
        else:
            bar_start = (hit.time // bar_duration) * bar_duration

        position = (hit.time - bar_start) / step_duration
        step = int(round(position)) % steps_per_bar
        deviation_ms = (position - round(position)) * step_duration * 1000.0

        if hit.kind not in patterns:
            patterns[hit.kind] = np.zeros(steps_per_bar)
            counts[hit.kind] = np.zeros(steps_per_bar)
            deviations[hit.kind] = []
        patterns[hit.kind][step] += hit.velocity
        counts[hit.kind][step] += 1
        deviations[hit.kind].append(deviation_ms)
        hit.grid_offset_ms = deviation_ms

    result: dict[str, list[float]] = {}
    total_bars = max(1, len(downbeats) if downbeats.size else 1)
    for kind, values in patterns.items():
        count = counts[kind]
        mean_velocity = np.divide(values, np.maximum(count, 1))
        # A step only counts as part of the pattern if it fires in a decent
        # share of bars; one-off fills should not become the groove.
        occupancy = count / total_bars
        mean_velocity[occupancy < 0.18] = 0.0
        result[kind] = [round(float(v), 3) for v in mean_velocity]

    humanisation = {
        kind: float(np.sqrt(np.mean(np.square(values))))
        for kind, values in deviations.items()
        if values
    }
    return result, humanisation


def name_groove(patterns: dict[str, list[float]], steps_per_bar: int = 16) -> tuple[str, float]:
    """Name the rhythmic family from the extracted patterns."""
    kick = np.array(patterns.get("kick", [0.0] * steps_per_bar))
    snare = np.array(patterns.get("snare", [0.0] * steps_per_bar))
    clap = np.array(patterns.get("clap", [0.0] * steps_per_bar))
    backbeat = np.maximum(snare, clap)
    hat = np.array(patterns.get("closed_hat", [0.0] * steps_per_bar))

    quarter = steps_per_bar // 4
    on_beats = kick[::quarter] > 0.05
    kick_count = int((kick > 0.05).sum())
    backbeat_on_2_4 = bool(backbeat[quarter] > 0.05 and backbeat[3 * quarter] > 0.05)
    hat_count = int((hat > 0.05).sum())

    # Four-on-the-floor is defined by a kick on every quarter — extra
    # sixteenth-note kicks between them are a rolling variation of it, not a
    # different groove. Requiring a low total kick count as well meant any
    # false positive from bleed reclassified the track as a breakbeat, which
    # then propagated into the genre guess.
    # Three of four quarters is enough. A real four-on-the-floor track drops
    # the odd kick for a fill, and — more often in practice — the detector
    # misses one under a loud clap. Demanding all four made the label
    # brittle in exactly the genre it exists to identify.
    on_beat_count = int(on_beats.sum())
    if on_beat_count >= 3:
        certainty = 0.9 if on_beat_count == 4 else 0.65
        if kick_count <= 6:
            return (
                "four-on-the-floor" + (" + offbeat hats" if hat_count >= 4 else "")
            ), certainty
        return "four-on-the-floor (rolling)", certainty * 0.85
    if backbeat_on_2_4 and kick_count >= 3:
        return "breakbeat", 0.7
    if backbeat.size > 2 and backbeat[2 * quarter] > 0.05 and kick_count <= 3:
        return "half-time", 0.7
    if kick_count >= 7:
        return "rolling / syncopated bass drum", 0.6
    if kick_count == 0 and hat_count > 0:
        return "percussion only", 0.6
    return "custom", 0.35


def pattern_to_string(pattern: list[float], steps_per_bar: int = 16) -> str:
    """Render a pattern as a step-sequencer row: ``X`` loud, ``x`` soft, ``.`` off."""
    out = []
    for i, value in enumerate(pattern):
        if i and i % 4 == 0:
            out.append("|")
        out.append("X" if value > 0.6 else "x" if value > 0.05 else ".")
    return "".join(out)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


#: Onset detection is run separately in each of these bands, and only the
#: listed classes compete for hits found there.
#:
#: A single full-band onset detector cannot represent a kick and a hi-hat
#: struck at the same instant — and in this repertoire that is not an edge
#: case, it is what happens on every downbeat. One onset gets one label, so
#: either the kick or the hat is silently lost, and whichever survives drags
#: the other's spectrum into its feature vector and gets misclassified.
#:
#: Splitting by band lets simultaneous events be detected independently, and
#: has the second benefit of constraining the classifier: nothing found only
#: above 4 kHz can be a kick, so that confusion becomes structurally
#: impossible rather than something the distance metric has to get right.
_BANDS: tuple[tuple[str, float, float, tuple[str, ...], float], ...] = (
    ("low", 20.0, 160.0, ("kick", "low_tom"), 0.10),
    # Toms are deliberately absent from the mid band. They are rare in this
    # repertoire, and the tom prototypes sit close enough to filtered bass and
    # hat bleed that they act as a sink for anything ambiguous — the extracted
    # pattern ends up reading as a tom groove that is not in the track. Toms
    # remain available in the low band, where a real floor tom is unmistakable.
    ("mid", 160.0, 1600.0, ("snare", "clap", "rimshot"), 0.09),
    ("high", 3500.0, 20000.0, ("closed_hat", "open_hat", "ride", "crash", "shaker"), 0.11),
)

#: Detections in different bands closer together than this describe the same
#: musical instant and are resolved against each other.
_COINCIDENCE_S = 0.025

#: Two hits of the same class closer together than this are the same event.
_DEDUPE_S = 0.028

#: Bands whose instruments form the rhythmic "body" of a hit. At most one of
#: these can be true at a given instant — a kick and a snare struck together
#: is a flam, not two events — whereas a cymbal from the high band genuinely
#: coincides with a body hit on most beats of most tracks.
_BODY_BANDS = ("low", "mid")


def _band_gate(band_name: str, full_features: np.ndarray) -> np.ndarray:
    """Boolean mask: does each candidate's full-band spectrum suit this band?

    Feature columns 1-4 are the energy fractions below 120 Hz, 120 Hz-1 kHz,
    1-5 kHz and above 5 kHz.
    """
    if full_features.shape[0] == 0:
        return np.zeros(0, dtype=bool)

    sub, low_mid, high_mid, top = (full_features[:, i] for i in (1, 2, 3, 4))

    if band_name == "low":
        # A genuine kick or floor tom is dominated by its bottom end.
        return sub > 0.28
    if band_name == "mid":
        # Snares and claps live here, but so do bass harmonics. Require real
        # mid-range presence *and* that the event is not bottom-heavy.
        return ((low_mid + high_mid) > 0.30) & (sub < 0.42)
    if band_name == "high":
        return (top + high_mid) > 0.32
    return np.ones(full_features.shape[0], dtype=bool)


def _resolve_coincidences(
    events: list[dict],
) -> list[dict]:
    """Collapse detections of one physical event across several bands.

    A kick has real energy up to 1 kHz, so it triggers the low *and* the mid
    detector; a snare reaches past 5 kHz and triggers the mid *and* the high
    one. Left alone, every hit in the track is counted two or three times
    under different names, and the extracted pattern becomes unreadable.

    Resolution rule: within one instant, keep the strongest body detection
    (low or mid) and, independently, the high-band detection if there is one.
    That reflects how a kit is actually played — one thing hit with each hand,
    one of which is usually a cymbal.
    """
    if not events:
        return []

    events = sorted(events, key=lambda e: e["time"])
    groups: list[list[dict]] = [[events[0]]]
    for event in events[1:]:
        if event["time"] - groups[-1][-1]["time"] <= _COINCIDENCE_S:
            groups[-1].append(event)
        else:
            groups.append([event])

    resolved: list[dict] = []
    for group in groups:
        bodies = [e for e in group if e["band"] in _BODY_BANDS]
        cymbals = [e for e in group if e["band"] == "high"]
        if bodies:
            # Strength is already normalised within each band, so comparing
            # across bands asks "which detector was more certain", not "which
            # frequency range was louder" — the latter would always pick the
            # bass end.
            resolved.append(max(bodies, key=lambda e: e["strength"]))
        if cymbals:
            resolved.append(max(cymbals, key=lambda e: e["strength"]))
    return resolved


def analyze_drums(
    y: np.ndarray,
    sr: int,
    *,
    downbeats: np.ndarray | None = None,
    bar_duration: float = 2.0,
    steps_per_bar: int = 16,
    min_confidence: float = 0.0,
) -> DrumAnalysis:
    """Transcribe drums from *y* — ideally the isolated drum stem.

    Works acceptably on a full mix too, which is the common case when neural
    separation is unavailable; the band-limited detection below is what makes
    that possible.
    """
    from retrack.analysis.rhythm import detect_onsets, onset_envelope, refine_on_waveform
    from retrack.audio.dsp import butter_filter

    events: list[dict] = []

    for band_name, low, high, allowed, delta in _BANDS:
        nyquist = sr * 0.5
        if low >= nyquist:
            continue
        try:
            band = butter_filter(
                y, sr, (low, min(high, nyquist - 100.0)), btype="band", order=4
            )
        except Exception:
            continue
        if float(np.max(np.abs(band))) < 1e-6:
            continue

        env, _ = onset_envelope(band, sr, n_bands=3)
        raw_times = detect_onsets(env, sr, delta=delta)
        if raw_times.size == 0:
            continue
        times = refine_on_waveform(band, sr, raw_times, search_ms=12.0)

        # Detector confidence, normalised within the band so it can be
        # compared against a different band's detector.
        frames = np.clip((raw_times * sr / HOP).astype(int), 0, env.size - 1)
        strengths = env[frames]
        median = float(np.median(strengths)) or 1.0
        strengths = strengths / median

        # Features come from the *band-limited* signal so the classifier sees
        # the instrument rather than whatever else was playing at that instant.
        features = hit_features(band, sr, times)
        labels, confidences = classify_hits(features, allowed=allowed)
        peaks = features[:, 8]
        velocities = np.clip(0.25 + peaks * 0.8, 0.05, 1.0)

        # Gate on the *full-band* spectrum of each candidate. A bass note has
        # enough mid-range harmonic content to trigger the mid detector, and
        # once band-limited it looks like a tom to the classifier. Asking
        # "where does this event's energy actually sit?" rejects it, and is
        # the difference between a readable pattern and one buried under
        # hundreds of phantom toms. This matters most when no neural
        # separation is available and the input is a full mix.
        full_features = hit_features(y, sr, times)
        keep = _band_gate(band_name, full_features)

        for i in range(times.size):
            if not keep[i]:
                continue
            events.append({
                "time": float(times[i]),
                "band": band_name,
                "kind": labels[i],
                "velocity": float(velocities[i]),
                "confidence": float(confidences[i]),
                "strength": float(strengths[i]),
            })

    if not events:
        log.info("drums: no onsets found")
        return DrumAnalysis(steps_per_bar=steps_per_bar)

    resolved = _resolve_coincidences(events)

    hits: list[DrumHit] = []
    last_time_by_kind: dict[str, float] = {}
    for event in resolved:
        if event["confidence"] < min_confidence:
            continue
        kind, time = event["kind"], event["time"]
        previous = last_time_by_kind.get(kind)
        if previous is not None and time - previous < _DEDUPE_S:
            continue
        last_time_by_kind[kind] = time
        hits.append(
            DrumHit(
                time=time,
                kind=kind,
                velocity=event["velocity"],
                confidence=event["confidence"],
            )
        )

    downbeat_array = downbeats if downbeats is not None else np.array([])
    patterns, humanisation = extract_patterns(
        hits, downbeat_array, bar_duration, steps_per_bar=steps_per_bar
    )
    groove, groove_confidence = name_groove(patterns, steps_per_bar)

    analysis = DrumAnalysis(
        hits=hits,
        patterns=patterns,
        groove_name=groove,
        groove_confidence=groove_confidence,
        steps_per_bar=steps_per_bar,
        humanisation_ms=humanisation,
    )

    counts = {kind: len(analysis.hits_of(kind)) for kind in patterns}
    log.info(
        "drums: %d hits — %s | groove '%s'",
        len(hits),
        ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda i: -i[1])[:5]),
        groove,
    )
    return analysis
