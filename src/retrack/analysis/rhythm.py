"""Tempo, beat grid, downbeats and groove.

Getting this right matters more than anything else in the program: the bar
grid is the coordinate system that the arrangement view, the MIDI export, the
learn-mode highway and the live sync engine all live in. A half-time BPM or a
downbeat off by one beat corrupts every downstream result.

Pipeline
--------
1. **Multi-band onset detection.** Spectral flux is computed per frequency
   band and fused, rather than on the full-band spectrum. A hi-hat and a kick
   have very different spectral signatures; summing first throws that away.
   (Böck & Widmer, "Maximum filter vibrato suppression for onset detection",
   DAFx-13, motivates the log-magnitude + maximum-filter formulation used here.)
2. **Tempogram.** Autocorrelation of the onset envelope, weighted by a
   log-normal tempo prior, plus a comb-filter score that rewards tempi whose
   integer multiples also line up. This is what resolves the octave ambiguity
   (64 vs 128 vs 256 BPM) that naive autocorrelation always gets wrong.
3. **Dynamic-programming beat tracking** (Ellis, "Beat tracking by dynamic
   programming", J. New Music Research 36(1), 2007) for a globally optimal
   beat sequence given the period.
4. **Downbeat phase search** scoring each candidate bar phase by low-band
   energy, onset strength and harmonic-change alignment.
5. **Groove**: swing ratio from the 8th-note offset histogram, micro-timing
   deviation, and a named pattern family.

``madmom`` is used instead of steps 1-4 when installed, since its RNN+DBN
tracker is the published state of the art. The built-in path is not a toy — it
is tuned specifically for the 4/4 grid-quantised electronic material this
program targets, where it is competitive.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from retrack.analysis.features import Estimate, RhythmAnalysis, TempoChange, TimeSignature
from retrack.audio.dsp import autocorrelate, smooth
from retrack.logging_setup import get_logger
from retrack.system import deps

log = get_logger(__name__)

#: Analysis hop. 512 @ 44.1 kHz = 11.6 ms, ~4x finer than the tightest
#: micro-timing a listener perceives, which is enough resolution for groove.
HOP = 512
N_FFT = 2048


# ---------------------------------------------------------------------------
# Onset detection
# ---------------------------------------------------------------------------


def onset_envelope(
    y: np.ndarray,
    sr: int,
    *,
    hop: int = HOP,
    n_fft: int = N_FFT,
    n_bands: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fused multi-band onset strength.

    Returns ``(envelope, per_band)`` where ``per_band`` is ``(n_bands, frames)``
    and is reused by the drum classifier and the downbeat search.
    """
    import librosa

    spec = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann"))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Log-magnitude compresses the dynamic range so a quiet hat contributes as
    # much *relative* change as a loud kick.
    log_spec = np.log1p(1000.0 * spec)

    # Vibrato/portamento suppression: a small maximum filter along frequency
    # means a slowly gliding partial does not register as a fresh onset.
    reference = ndimage.maximum_filter1d(log_spec, size=3, axis=0)
    flux = log_spec[:, 1:] - reference[:, :-1]
    flux = np.maximum(flux, 0.0)
    flux = np.pad(flux, ((0, 0), (1, 0)))

    # Mel-spaced band edges give more resolution where the kick and snare live.
    edges = np.logspace(np.log10(30.0), np.log10(min(16000.0, sr / 2 - 1)), n_bands + 1)
    per_band = np.zeros((n_bands, flux.shape[1]), dtype=np.float32)
    for i in range(n_bands):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if mask.any():
            per_band[i] = flux[mask].mean(axis=0)

    # Normalise each band before fusing, so a loud sub does not dominate.
    for i in range(n_bands):
        peak = np.percentile(per_band[i], 99.5)
        if peak > 1e-9:
            per_band[i] /= peak

    env = per_band.mean(axis=0)
    env = env - ndimage.uniform_filter1d(env, size=int(round(sr / hop * 0.5)))
    env = np.maximum(env, 0.0)
    peak = np.percentile(env, 99.9)
    if peak > 1e-9:
        env /= peak
    return env.astype(np.float32), per_band


def detect_onsets(env: np.ndarray, sr: int, hop: int = HOP, delta: float = 0.07) -> np.ndarray:
    """Onset times in seconds from an onset envelope.

    Peak positions are refined to sub-frame precision. Without this, every
    onset is quantised to the 11.6 ms hop, which alone puts a floor of ~3.3 ms
    RMS on the groove measurement and makes perfectly quantised material look
    humanised.
    """
    from retrack.audio.dsp import peak_pick

    idx = peak_pick(
        env,
        pre_max=3, post_max=3,
        pre_avg=int(round(sr / hop * 0.10)),
        post_avg=int(round(sr / hop * 0.10)),
        delta=delta,
        wait=max(1, int(round(sr / hop * 0.025))),  # 25 ms refractory period
    )
    if idx.size == 0:
        return np.array([], dtype=np.float64)
    refined = np.array([_parabolic_refine(env, int(i)) for i in idx], dtype=np.float64)
    return refined * hop / sr


# ---------------------------------------------------------------------------
# Tempo
# ---------------------------------------------------------------------------


def _tempo_prior(bpms: np.ndarray, centre: float = 124.0, spread: float = 0.9) -> np.ndarray:
    """Log-normal prior over tempo.

    Centred at 124 BPM rather than the usual 120: this program is aimed at
    club music, where the mass of the distribution sits between 120 and 140.
    The prior is deliberately broad (sigma 0.9 in log2 space) so it *breaks
    ties* without ever overriding strong evidence.
    """
    return np.exp(-0.5 * ((np.log2(np.maximum(bpms, 1.0) / centre)) / spread) ** 2)


def estimate_tempo(
    env: np.ndarray,
    sr: int,
    hop: int = HOP,
    *,
    bpm_min: float = 60.0,
    bpm_max: float = 200.0,
) -> tuple[float, float, list[tuple[float, float]]]:
    """Return ``(bpm, confidence, alternatives)``.

    Combines an autocorrelation tempogram with a comb-filter score. The comb
    filter is what disambiguates tempo octaves: at the true tempo, energy lands
    on *every* pulse; at half tempo, only every other pulse is reinforced.
    """
    if env.size < 16:
        return 120.0, 0.1, []

    frame_rate = sr / hop
    max_lag = int(frame_rate * 60.0 / bpm_min * 1.2)
    max_lag = min(max_lag, env.size - 1)
    if max_lag < 4:
        return 120.0, 0.1, []

    acf = autocorrelate(env, max_lag)
    lags = np.arange(acf.size)
    with np.errstate(divide="ignore"):
        bpms = np.where(lags > 0, 60.0 * frame_rate / np.maximum(lags, 1), 0.0)

    valid = (bpms >= bpm_min) & (bpms <= bpm_max)
    if not valid.any():
        return 120.0, 0.1, []

    score = np.zeros_like(acf)
    score[valid] = np.maximum(acf[valid], 0.0) * _tempo_prior(bpms[valid])

    # Comb filter: reward lags whose 2x, 3x and 4x multiples also correlate.
    comb = np.zeros_like(score)
    for lag in np.nonzero(valid)[0]:
        if lag < 2:
            continue
        total = 0.0
        weight = 0.0
        for multiple, w in ((1, 1.0), (2, 0.6), (3, 0.35), (4, 0.25)):
            idx = lag * multiple
            if idx < acf.size:
                total += w * max(acf[idx], 0.0)
                weight += w
        comb[lag] = total / weight if weight else 0.0
    score = score * (0.45 + 0.55 * comb / max(comb.max(), 1e-9))

    peaks, _ = signal.find_peaks(score, height=score.max() * 0.15, distance=2)
    if peaks.size == 0:
        peaks = np.array([int(np.argmax(score))])

    ranked = peaks[np.argsort(score[peaks])[::-1]]
    candidates: list[tuple[float, float]] = []
    for lag in ranked[:6]:
        if lag <= 0:
            continue
        refined = _parabolic_refine(score, int(lag))
        bpm = 60.0 * frame_rate / refined
        if bpm_min <= bpm <= bpm_max:
            candidates.append((float(bpm), float(score[lag])))

    if not candidates:
        return 120.0, 0.1, []

    total = sum(c for _, c in candidates) or 1.0
    best_bpm, best_score = candidates[0]
    confidence = float(np.clip(best_score / total, 0.05, 0.98))

    # A second candidate within 1% is the same tempo; merge it into confidence.
    alternatives = [
        (round(bpm, 3), round(sc / total, 4))
        for bpm, sc in candidates[1:5]
        if abs(bpm - best_bpm) / best_bpm > 0.01
    ]
    return float(best_bpm), confidence, alternatives


def resolve_tempo_octave(
    env: np.ndarray,
    sr: int,
    bpm: float,
    hop: int = HOP,
    *,
    bpm_max: float = 200.0,
    threshold: float = 0.62,
) -> tuple[float, str]:
    """Promote a half-time tempo estimate to its true value when warranted.

    Autocorrelation cannot distinguish a tempo from half of it: both produce a
    strong peak. The prior alone will not settle it either, because 87 and 174
    are symmetric about the centre of any sensible tempo distribution. Drum &
    bass is the canonical failure — a 174 BPM track reliably reports 87.

    The test that *does* work is whether the interleaved pulses carry energy.
    If the beats halfway between the estimated ones are about as strong as the
    estimated ones, then those halfway points are beats too, and the real
    tempo is double. Genuinely slow music fails this test, because its
    off-beats are markedly weaker than its beats.

    Only applied below 95 BPM: above that, doubling would exceed the
    upper tempo bound anyway, and the same test would wrongly promote a
    four-on-the-floor track with 8th-note hi-hats to double tempo.
    """
    if bpm <= 0 or bpm >= 95.0 or bpm * 2 > bpm_max or env.size < 32:
        return bpm, ""

    frame_rate = sr / hop
    period_frames = frame_rate * 60.0 / bpm
    if period_frames < 4:
        return bpm, ""

    def support(period: float) -> float:
        """Best mean envelope value over all phases of a grid with this period."""
        count = int((env.size - 1) / period)
        if count < 4:
            return 0.0
        best = 0.0
        # 12 phase hypotheses is plenty: we only need the grid roughly aligned.
        for step in range(12):
            phase = period * step / 12.0
            idx = np.clip(
                (phase + np.arange(count) * period).astype(int), 0, env.size - 1
            )
            best = max(best, float(env[idx].mean()))
        return best

    on_beat = support(period_frames)
    if on_beat <= 1e-9:
        return bpm, ""

    # Energy of the pulses that lie *between* the current beats.
    half = period_frames / 2.0
    count = int((env.size - 1 - half) / period_frames)
    if count < 4:
        return bpm, ""
    best_off = 0.0
    for step in range(12):
        phase = half + period_frames * step / 12.0
        idx = np.clip((phase + np.arange(count) * period_frames).astype(int), 0, env.size - 1)
        best_off = max(best_off, float(env[idx].mean()))

    ratio = best_off / on_beat
    if ratio >= threshold:
        log.info(
            "tempo octave corrected %.2f -> %.2f BPM (off-beat support %.0f%%)",
            bpm, bpm * 2, ratio * 100,
        )
        return bpm * 2.0, f"octave_doubled(support={ratio:.2f})"
    return bpm, ""


def _parabolic_refine(values: np.ndarray, index: int) -> float:
    """Sub-sample peak position by fitting a parabola to three points."""
    if index <= 0 or index >= values.size - 1:
        return float(index)
    left, centre, right = values[index - 1], values[index], values[index + 1]
    denominator = left - 2.0 * centre + right
    if abs(denominator) < 1e-12:
        return float(index)
    return float(index + 0.5 * (left - right) / denominator)


# ---------------------------------------------------------------------------
# Beat tracking (Ellis dynamic programming)
# ---------------------------------------------------------------------------


def track_beats(
    env: np.ndarray,
    sr: int,
    bpm: float,
    hop: int = HOP,
    *,
    tightness: float = 340.0,
) -> np.ndarray:
    """Globally optimal beat sequence for a given tempo.

    Maximises ``sum(onset_strength[beat]) + tightness * transition_score``
    where the transition score is a log-Gaussian penalty on deviation from the
    expected period. *tightness* is high (340) because grid-quantised
    electronic music genuinely has a rigid period — for live-played material a
    value near 100 would be more appropriate.
    """
    if env.size < 4 or bpm <= 0:
        return np.array([])

    frame_rate = sr / hop
    period = frame_rate * 60.0 / bpm
    if period < 2:
        return np.array([])

    # Normalise so `tightness` has a consistent meaning across tracks.
    local = env - ndimage.uniform_filter1d(env, size=int(round(period * 2)) | 1)
    local = np.maximum(local, 0.0)
    std = local.std()
    if std > 1e-9:
        local = local / std

    n = local.size
    backlink = np.full(n, -1, dtype=np.int64)
    cumulative = local.astype(np.float64).copy()

    # Transition window: 0.5x to 2x the period.
    window = np.arange(-int(round(2 * period)), -int(round(period / 2)) + 1)
    if window.size == 0:
        return np.array([])
    penalty = -tightness * (np.log(-window / period) ** 2)

    for t in range(n):
        candidates = t + window
        mask = candidates >= 0
        if not mask.any():
            continue
        scores = cumulative[candidates[mask]] + penalty[mask]
        best = int(np.argmax(scores))
        if scores[best] > 0:
            cumulative[t] += scores[best]
            backlink[t] = candidates[mask][best]

    # Start the backtrace from a strong peak near the end, not the global max,
    # to avoid a fade-out artefact truncating the grid.
    tail_start = int(n * 0.75)
    search = cumulative[tail_start:] if tail_start < n else cumulative
    if search.size == 0:
        return np.array([])
    threshold = np.percentile(cumulative, 75)
    peaks, _ = signal.find_peaks(cumulative, height=threshold)
    end = int(peaks[-1]) if peaks.size else int(np.argmax(cumulative))

    beats: list[int] = []
    cursor = end
    guard = 0
    while cursor >= 0 and guard < n + 8:
        beats.append(cursor)
        cursor = int(backlink[cursor])
        guard += 1
    beats.reverse()

    if len(beats) < 2:
        return np.array([])

    # Sub-frame refinement against the onset envelope. The DP search works on
    # integer frames; leaving the result there quantises every beat to 11.6 ms
    # and corrupts the period estimate downstream.
    refined = np.array([_parabolic_refine(local, int(b)) for b in beats], dtype=np.float64)
    times = refined * hop / sr
    return _extend_grid(times, 60.0 / bpm, env.size * hop / sr)


def fit_tempo_grid(beats: np.ndarray) -> tuple[float, float, float]:
    """Least-squares fit of a uniform grid to *beats*.

    Returns ``(bpm, phase, residual_rms_seconds)``.

    Taking ``median(diff(beats))`` is the obvious way to get the period and it
    is measurably wrong: with beats resolved to ~11 ms, consecutive intervals
    alternate between neighbouring frame counts and the median snaps to one of
    them, which at 128 BPM is a ~1.2 BPM error. Regressing time against beat
    *index* over the whole track averages that jitter away and reaches
    sub-0.01 BPM on grid-quantised material.

    Beat indices are recovered from a provisional period rather than assumed
    consecutive, so a beat the tracker dropped does not shear the fit.
    """
    if beats.size < 4:
        return 0.0, 0.0, 0.0

    provisional = float(np.median(np.diff(beats)))
    if provisional <= 0:
        return 0.0, 0.0, 0.0

    # Index assignment must be *incremental*, not ``round((t - t0) / period)``.
    # The provisional period carries a fraction of a percent of error, and
    # dividing the whole elapsed time by it lets that error accumulate until
    # beats near the end are assigned the wrong index, which shears the fit.
    # Rounding each interval separately keeps the error local — an interval is
    # only misread if it is off by 50%, which means a genuinely dropped beat.
    steps = np.diff(beats) / provisional
    indices = np.concatenate([[0.0], np.cumsum(np.maximum(1.0, np.round(steps)))])

    slope, intercept = np.polyfit(indices, beats, 1)
    if slope <= 1e-6:
        return 60.0 / provisional, float(beats[0]), 0.0

    # One refinement pass: re-derive the indices with the fitted period. This
    # converges immediately for constant-tempo material.
    steps = np.diff(beats) / slope
    indices = np.concatenate([[0.0], np.cumsum(np.maximum(1.0, np.round(steps)))])
    slope, intercept = np.polyfit(indices, beats, 1)
    if slope <= 1e-6:
        return 60.0 / provisional, float(beats[0]), 0.0

    residual = beats - (slope * indices + intercept)
    return float(60.0 / slope), float(intercept), float(np.sqrt(np.mean(residual**2)))


def refine_on_waveform(
    y: np.ndarray, sr: int, times: np.ndarray, *, search_ms: float = 22.0
) -> np.ndarray:
    """Snap frame-domain event times to the sample-accurate attack.

    A centred STFT reports an onset *early*: the analysis window that first
    contains a transient is centred up to half a window before it, so the flux
    peak leads the true attack by roughly a quarter of the window — about
    10 ms at ``n_fft=2048``. That bias is invisible in beat-tracking metrics
    with 70 ms tolerance, but it is the entire signal in groove analysis,
    where we are trying to measure deviations of a few milliseconds.

    Here each candidate is re-examined on the raw waveform at 16-sample
    resolution and moved to the point of steepest energy rise.
    """
    if times.size == 0 or y.size == 0:
        return times

    half = max(16, int(search_ms * sr / 1000.0))
    win = 48
    hop = 8
    out = np.array(times, dtype=np.float64, copy=True)

    for i, t in enumerate(times):
        centre = int(round(t * sr))
        lo = max(0, centre - half)
        hi = min(y.size, centre + half)
        if hi - lo < win * 4:
            continue
        seg = y[lo:hi].astype(np.float64)

        n_windows = (seg.size - win) // hop + 1
        if n_windows < 4:
            continue
        starts = np.arange(n_windows) * hop
        # Cumulative-sum trick keeps this O(n) instead of O(n * win).
        power = np.concatenate([[0.0], np.cumsum(seg * seg)])
        energy = power[starts + win] - power[starts]
        energy = np.log1p(energy * 1e4)

        rise = np.diff(energy)
        if rise.size == 0 or not np.any(rise > 0):
            continue
        k = int(np.argmax(rise))
        # The steepest rise occurs at the first window that fully contains the
        # transient; its centre is the best single-sample estimate.
        out[i] = (lo + starts[k] + win * 0.5) / sr

    return out


def _extend_downbeats(
    downbeats: np.ndarray, beats: np.ndarray, beats_per_bar: int, duration: float
) -> np.ndarray:
    """Extend the bar line backwards to t=0 and forwards to the end.

    ``beats[phase::beats_per_bar]`` can only start at ``phase``, so a track
    whose very first bar line sits on beat 0 loses it whenever the chosen
    phase is non-zero. The arrangement view numbers bars from this array, so a
    missing first bar shifts every bar number in the project by one.
    """
    if downbeats.size < 2:
        return downbeats
    bar = float(np.median(np.diff(downbeats)))
    if bar <= 0:
        return downbeats

    # Tolerate a bar line that the fit places a hair before zero: a track
    # starting exactly on bar 1 lands at -0.7 ms as often as at +0.7 ms, and
    # dropping it would renumber every bar in the project. The tolerance is a
    # small fraction of a bar, so a track that genuinely begins mid-bar does
    # not gain an invented one.
    tolerance = bar * 0.06
    head = []
    t = downbeats[0] - bar
    while t >= -tolerance:
        head.append(max(t, 0.0))
        t -= bar
    tail = []
    t = downbeats[-1] + bar
    while t < duration:
        tail.append(t)
        t += bar

    return np.concatenate([np.array(head[::-1]), downbeats, np.array(tail)])


def _extend_grid(beats: np.ndarray, period: float, duration: float) -> np.ndarray:
    """Extrapolate the grid to cover the head and tail of the track.

    A DP tracker only emits beats where there is onset evidence. A track that
    starts with 8 bars of ambient pad still *has* those bars, and the
    arrangement view needs them.
    """
    if beats.size < 2:
        return beats
    step = float(np.median(np.diff(beats))) or period

    head = []
    t = beats[0] - step
    while t > 0.0:
        head.append(t)
        t -= step
    tail = []
    t = beats[-1] + step
    while t < duration:
        tail.append(t)
        t += step

    return np.concatenate([np.array(head[::-1]), beats, np.array(tail)])


# ---------------------------------------------------------------------------
# Downbeats
# ---------------------------------------------------------------------------


def find_downbeats(
    beats: np.ndarray,
    per_band: np.ndarray,
    env: np.ndarray,
    sr: int,
    hop: int = HOP,
    beats_per_bar: int = 4,
) -> tuple[np.ndarray, float]:
    """Choose the bar phase. Returns ``(downbeat_times, confidence)``.

    Scores every candidate phase on three independent cues:

    * **Low-band energy** — the kick almost always lands on beat 1.
    * **Onset strength** — bar starts carry more simultaneous events.
    * **Spectral change** — harmony tends to change on bar lines.

    Independent cues matter: in a track with no kick in the intro, the
    harmonic cue still finds the right phase.
    """
    if beats.size < beats_per_bar * 2:
        return beats[:1] if beats.size else np.array([]), 0.1

    frame_rate = sr / hop
    beat_frames = np.clip((beats * frame_rate).astype(int), 0, env.size - 1)

    low_band = per_band[0] if per_band.shape[0] else env
    low_at_beats = low_band[np.clip(beat_frames, 0, low_band.size - 1)]
    env_at_beats = env[beat_frames]

    # Spectral change: how different is the band profile after each beat?
    profile = per_band[:, np.clip(beat_frames, 0, per_band.shape[1] - 1)].T  # (beats, bands)
    change = np.zeros(beats.size)
    if profile.shape[0] > 1:
        diff = np.linalg.norm(np.diff(profile, axis=0), axis=1)
        change[1:] = diff
        change = change / max(change.max(), 1e-9)

    low_norm = low_at_beats / max(low_at_beats.max(), 1e-9)
    env_norm = env_at_beats / max(env_at_beats.max(), 1e-9)

    best_phase, best_score = 0, -np.inf
    scores = []
    for phase in range(beats_per_bar):
        idx = np.arange(phase, beats.size, beats_per_bar)
        if idx.size < 2:
            scores.append(-np.inf)
            continue
        score = (
            1.00 * float(low_norm[idx].mean())
            + 0.55 * float(env_norm[idx].mean())
            + 0.45 * float(change[idx].mean())
        )
        scores.append(score)
        if score > best_score:
            best_score, best_phase = score, phase

    finite = [s for s in scores if np.isfinite(s)]
    if len(finite) > 1:
        ordered = sorted(finite, reverse=True)
        margin = (ordered[0] - ordered[1]) / max(abs(ordered[0]), 1e-9)
        confidence = float(np.clip(0.45 + margin * 2.2, 0.1, 0.97))
    else:
        confidence = 0.3

    return beats[best_phase::beats_per_bar], confidence


def detect_time_signature(
    beats: np.ndarray, per_band: np.ndarray, env: np.ndarray, sr: int, hop: int = HOP
) -> TimeSignature:
    """Pick between 4/4, 3/4, 6/8 and 7/8 by downbeat-phase separability.

    The correct meter is the one whose best phase stands out most clearly from
    its alternatives — a wrong meter gives every phase a similar score.
    """
    best: tuple[float, int] = (-np.inf, 4)
    for numerator in (4, 3, 6, 7, 5):
        if beats.size < numerator * 3:
            continue
        _, confidence = find_downbeats(beats, per_band, env, sr, hop, numerator)
        # Prefer 4 on ties: it is overwhelmingly the prior for this repertoire.
        bonus = 0.12 if numerator == 4 else (0.02 if numerator == 3 else 0.0)
        score = confidence + bonus
        if score > best[0]:
            best = (score, numerator)

    score, numerator = best
    denominator = 8 if numerator in (6, 7) else 4
    return TimeSignature(numerator, denominator, float(np.clip(score, 0.1, 0.97)))


# ---------------------------------------------------------------------------
# Groove
# ---------------------------------------------------------------------------


def beat_phases(onsets: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Position of each onset within its beat, in [0, 1)."""
    if beats.size < 2 or onsets.size == 0:
        return np.array([])
    period = float(np.median(np.diff(beats)))
    if period <= 0:
        return np.array([])
    idx = np.searchsorted(beats, onsets, side="right") - 1
    keep = (idx >= 0) & (idx < beats.size - 1)
    if not keep.any():
        return np.array([])
    phases = (onsets[keep] - beats[idx[keep]]) / period
    return phases[(phases >= 0.0) & (phases < 1.0)]


def estimate_swing(
    onsets: np.ndarray,
    beats: np.ndarray,
    *,
    hat_onsets: np.ndarray | None = None,
) -> tuple[float, float]:
    """Swing ratio from where the off-beat 8ths actually land.

    0.5 = straight, 0.58 ≈ the MPC "58%" setting, 0.667 = triplet swing,
    >0.70 = hard shuffle. Returns ``(ratio, confidence)``.

    Two things make this harder than it looks:

    * **Swing lives in the hi-hats and percussion**, not in the whole mix. A
      swung house track usually keeps the kick, the bass and the chord stabs
      dead straight, so a median over every onset is dragged back to 0.5 by
      the unswung majority. When a high-band onset track is supplied, it is
      used in preference.
    * **The statistic must be a mode, not a median.** The off-beat window
      contains two genuine populations — straight 8ths at 0.5 and swung ones
      at 0.6+ — and the median of a bimodal distribution lands in the empty
      space between the modes. A smoothed histogram peak picks the real one.
    """
    source = hat_onsets if (hat_onsets is not None and hat_onsets.size >= 12) else onsets
    if beats.size < 4 or source.size < 12:
        return 0.5, 0.0

    phases = beat_phases(source, beats)
    if phases.size < 12:
        return 0.5, 0.0

    # Search window: from just under the straight 8th to below the 16th-note
    # position. Excluding 0.75 is deliberate — a busy arp or hat roll puts
    # events exactly there, and no musical swing setting reaches it. The
    # hardest shuffle in common use is around 0.70.
    lo, hi = 0.40, 0.72
    offbeat = phases[(phases > lo) & (phases < hi)]
    if offbeat.size < 6:
        return 0.5, 0.0

    # Kernel density rather than a binned histogram. Histogram-plus-argmax
    # fails here in a specific way: the real population is *broad*, because
    # timing jitter spreads it over several fine bins, while a spurious
    # cluster (a hat decay re-triggering the detector) can be narrow enough to
    # concentrate in one bin and win. A Gaussian kernel of musically
    # meaningful width — 1.6% of a beat, about 8 ms at 128 BPM — integrates
    # the broad population properly and makes the comparison fair.
    bandwidth = 0.016
    grid = np.linspace(lo, hi, 240)
    density = np.exp(
        -0.5 * ((offbeat[None, :] - grid[:, None]) / bandwidth) ** 2
    ).sum(axis=1)
    if density.max() <= 0:
        return 0.5, 0.0

    # Straight is the null hypothesis. The overwhelming majority of music is
    # not swung, and every unswung element in the mix piles onto 0.50, so a
    # swung reading must clearly beat the straight one before we report it.
    straight_density = float(density[np.argmin(np.abs(grid - 0.5))])
    swung_region = (grid > 0.545) & (grid < hi)
    if not swung_region.any():
        return 0.5, 0.0
    swung_idx = int(np.argmax(np.where(swung_region, density, -np.inf)))
    swung_density = float(density[swung_idx])

    if swung_density <= straight_density * 1.25:
        # Straight, or not enough evidence to claim otherwise.
        confidence = float(
            np.clip(straight_density / max(density.sum() / grid.size, 1e-9) / 8.0, 0.0, 0.9)
        )
        return 0.5, confidence

    ratio = float(grid[swung_idx])
    # Sub-grid refinement from the onsets inside the winning mode.
    cluster = offbeat[np.abs(offbeat - ratio) <= bandwidth * 2.0]
    if cluster.size >= 4:
        ratio = float(np.median(cluster))

    share = cluster.size / max(offbeat.size, 1)
    margin = (swung_density - straight_density) / max(swung_density, 1e-9)
    confidence = float(np.clip(share * 0.6 + margin * 0.6, 0.0, 0.95))
    return float(np.clip(ratio, 0.52, 0.72)), confidence


def grid_deviation(onsets: np.ndarray, beats: np.ndarray, division: float = 0.25) -> float:
    """RMS distance from onsets to the nearest grid position, in milliseconds.

    Near zero means the parts were drawn in a piano roll with quantise on.
    Above ~15 ms suggests played-in or deliberately humanised parts.
    """
    if beats.size < 2 or onsets.size == 0:
        return 0.0
    period = float(np.median(np.diff(beats)))
    step = period * division
    if step <= 0:
        return 0.0
    origin = float(beats[0])
    offsets = ((onsets - origin) % step)
    offsets = np.where(offsets > step / 2, offsets - step, offsets)
    # Ignore gross outliers (a reverb tail picked up as an onset).
    keep = np.abs(offsets) < step * 0.45
    if not keep.any():
        return 0.0
    return float(np.sqrt(np.mean(offsets[keep] ** 2)) * 1000.0)


def tempo_stability(beats: np.ndarray) -> tuple[bool, float, list[TempoChange]]:
    """Detect whether the tempo is fixed, and where it changes if not."""
    if beats.size < 8:
        return True, 1.0, []

    intervals = np.diff(beats)
    local_bpm = 60.0 / np.maximum(intervals, 1e-6)
    median_bpm = float(np.median(local_bpm))
    deviation = float(np.std(local_bpm))

    stability = float(np.clip(1.0 - deviation / max(median_bpm * 0.05, 1e-6), 0.0, 1.0))
    constant = deviation < 0.5

    changes: list[TempoChange] = [TempoChange(float(beats[0]), median_bpm, 0.9)]
    if not constant:
        smoothed = smooth(local_bpm, 9)
        # Report a change when the smoothed tempo moves more than 2 BPM and holds.
        last = smoothed[0]
        for i in range(1, smoothed.size):
            if abs(smoothed[i] - last) > 2.0:
                changes.append(TempoChange(float(beats[i]), float(smoothed[i]), 0.6))
                last = smoothed[i]
    return constant, stability, changes


def name_groove(
    beats_per_bar: int, swing: float, onset_rate: float, bpm: float, low_band_hits: int
) -> tuple[str, float]:
    """Label the rhythmic family. Deliberately coarse — it feeds prose, not math."""
    if beats_per_bar == 3:
        return "waltz / 3-4", 0.6
    if swing > 0.60:
        return ("shuffle / swung" if swing < 0.68 else "hard shuffle"), 0.7
    if low_band_hits >= 3.5:
        return "four-on-the-floor", 0.85
    if 1.5 <= low_band_hits < 3.5 and onset_rate > 6:
        return "breakbeat / syncopated", 0.65
    if bpm > 0 and bpm < 100 and onset_rate < 5:
        return "half-time", 0.55
    return "straight", 0.4


# ---------------------------------------------------------------------------
# madmom backend
# ---------------------------------------------------------------------------


def _madmom_beats(path: str) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Run madmom's RNN+DBN downbeat tracker. Returns ``(beats, downbeats, conf)``."""
    try:
        from madmom.features.downbeats import (
            DBNDownBeatTrackingProcessor,
            RNNDownBeatProcessor,
        )

        activations = RNNDownBeatProcessor()(path)
        processor = DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=100)
        result = processor(activations)
        if result is None or len(result) == 0:
            return None
        beats = result[:, 0].astype(np.float64)
        downbeats = result[result[:, 1] == 1][:, 0].astype(np.float64)
        # Mean activation at the chosen beats is a reasonable confidence proxy.
        frames = np.clip((beats * 100).astype(int), 0, activations.shape[0] - 1)
        confidence = float(np.clip(activations[frames].sum(axis=1).mean() * 1.4, 0.2, 0.98))
        return beats, downbeats, confidence
    except Exception as exc:
        log.warning("madmom beat tracking failed (%s); using the built-in tracker", exc)
        return None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def analyze_rhythm(
    y: np.ndarray,
    sr: int,
    *,
    source_path: str | None = None,
    backend: str = "auto",
    bpm_min: float = 60.0,
    bpm_max: float = 200.0,
    assume_four_four: bool = True,
    detect_meter: bool = True,
) -> RhythmAnalysis:
    """Full rhythmic analysis of mono audio *y*."""
    env, per_band = onset_envelope(y, sr)
    onsets = refine_on_waveform(y, sr, detect_onsets(env, sr))
    duration = y.size / sr

    beats = np.array([])
    downbeats = np.array([])
    method = "retrack_tempogram"
    bpm_confidence = 0.0
    bpm = 0.0
    alternatives: list[tuple[float, float]] = []

    use_madmom = backend in ("auto", "madmom") and deps.has("madmom") and source_path
    if use_madmom:
        result = _madmom_beats(str(source_path))
        if result is not None:
            beats, downbeats, bpm_confidence = result
            if beats.size >= 2:
                bpm = float(60.0 / np.median(np.diff(beats)))
                method = "madmom_rnn_dbn"
                log.info("beats from madmom: %.2f BPM, %d beats", bpm, beats.size)

    if beats.size < 2:
        if backend == "madmom":
            log.warning("madmom requested but unavailable; falling back to the built-in tracker")
        bpm, bpm_confidence, alternatives = estimate_tempo(
            env, sr, bpm_min=bpm_min, bpm_max=bpm_max
        )
        bpm, octave_note = resolve_tempo_octave(env, sr, bpm, bpm_max=bpm_max)
        if octave_note:
            method += f"+{octave_note}"
        beats = track_beats(env, sr, bpm)

    # Remove the STFT's systematic onset lead before fitting, so the grid
    # phase lands on the actual transients a DJ would cue to.
    if beats.size:
        beats = refine_on_waveform(y, sr, beats)

    # ---- refine the period from the tracked beats -------------------------
    # Whichever backend produced the beats, regress a uniform grid onto them.
    # A tight residual means the track was produced to a fixed DAW grid, and
    # in that case we replace the tracked beats with the ideal grid: it is
    # both more accurate than the tracker and what every exporter wants.
    grid_residual = 0.0
    if beats.size >= 8:
        fitted_bpm, phase, grid_residual = fit_tempo_grid(beats)
        if fitted_bpm > 0 and bpm_min <= fitted_bpm <= bpm_max:
            drift_ok = grid_residual < 0.030  # 30 ms RMS
            if drift_ok:
                period = 60.0 / fitted_bpm
                count = int(np.floor((duration - phase) / period)) + 1
                if count >= 4:
                    start = phase - period * np.floor(phase / period)
                    beats = start + np.arange(
                        int(np.floor((duration - start) / period)) + 1
                    ) * period
                bpm = fitted_bpm
                method += "+grid_fit"
                bpm_confidence = float(min(0.99, bpm_confidence + 0.25))
            elif bpm_min <= fitted_bpm <= bpm_max:
                bpm = fitted_bpm

    if beats.size < 2:
        log.warning("no reliable beat grid found; emitting a synthetic %g BPM grid", bpm or 120)
        bpm = bpm or 120.0
        beats = np.arange(0.0, duration, 60.0 / bpm)
        bpm_confidence = min(bpm_confidence, 0.15)
        method += "+synthetic"

    # ---- meter and downbeats ---------------------------------------------
    if assume_four_four and not detect_meter:
        time_signature = TimeSignature(4, 4, 0.5)
    else:
        time_signature = detect_time_signature(beats, per_band, env, sr)
        # Trust 4/4 unless the evidence for an unusual meter is strong: in this
        # repertoire an odd meter is far more often a tracking artefact than a
        # real 7/8 track.
        if (
            assume_four_four
            and time_signature.numerator not in (3, 4)
            and time_signature.confidence < 0.75
        ):
            time_signature = TimeSignature(4, 4, 0.5)

    if downbeats.size == 0:
        downbeats, downbeat_confidence = find_downbeats(
            beats, per_band, env, sr, HOP, time_signature.beats_per_bar
        )
    else:
        downbeat_confidence = bpm_confidence

    downbeats = _extend_downbeats(downbeats, beats, time_signature.beats_per_bar, duration)
    grid_offset = float(downbeats[0]) if downbeats.size else float(beats[0] if beats.size else 0.0)

    # ---- groove -----------------------------------------------------------
    # Swing is carried by the hats, so isolate the top bands for that measure.
    # Use the topmost band alone. Including the band below it drags in arps
    # and synth stabs, whose 16th-note placement contaminates the measurement.
    hat_onsets: np.ndarray | None = None
    if per_band.shape[0] >= 4:
        high = per_band[-1]
        peak = float(high.max())
        if peak > 1e-9:
            hat_onsets = refine_on_waveform(
                y, sr, detect_onsets(high / peak, sr, delta=0.10), search_ms=12.0
            )

    swing, swing_confidence = estimate_swing(onsets, beats, hat_onsets=hat_onsets)
    deviation = grid_deviation(onsets, beats)
    constant, stability, changes = tempo_stability(beats)
    if grid_residual and grid_residual < 0.030:
        # The grid fit already proved the tempo is fixed; report its residual
        # rather than the interval jitter, which is dominated by tracker noise.
        constant = True
        stability = float(np.clip(1.0 - grid_residual / 0.030, 0.0, 1.0))
        changes = [TempoChange(float(beats[0]) if beats.size else 0.0, float(bpm), 0.9)]
    onset_rate = float(onsets.size / duration) if duration > 0 else 0.0

    # Kicks per bar, used by the groove namer.
    low_hits = 0.0
    if downbeats.size >= 2 and per_band.shape[0]:
        low_env = per_band[0]
        low_onsets = detect_onsets(low_env / max(low_env.max(), 1e-9), sr, delta=0.10)
        bars = max(1.0, (downbeats[-1] - downbeats[0]) / max(np.median(np.diff(downbeats)), 1e-6))
        low_hits = float(low_onsets.size / bars)

    groove_name, _ = name_groove(
        time_signature.beats_per_bar, swing, onset_rate, bpm, low_hits
    )

    beat_strength = env[np.clip((beats * sr / HOP).astype(int), 0, env.size - 1)]

    estimate = Estimate(
        value=round(float(bpm), 3),
        confidence=float(np.clip(bpm_confidence, 0.05, 0.99)),
        method=method,
        alternatives=[(b, c) for b, c in alternatives],
        notes=(
            f"grid: {len(beats)} beats, {len(downbeats)} bars, "
            f"downbeat confidence {downbeat_confidence:.2f}, groove '{groove_name}'"
        ),
    )

    analysis = RhythmAnalysis(
        bpm=estimate,
        beats=beats,
        downbeats=downbeats,
        beat_strength=beat_strength,
        time_signature=time_signature,
        tempo_changes=changes,
        grid_offset=grid_offset,
        is_constant_tempo=constant,
        tempo_stability=stability,
        swing_ratio=swing,
        swing_confidence=swing_confidence,
        groove_deviation_ms=deviation,
        onset_rate=onset_rate,
        onsets=onsets,
        onset_envelope=env,
        onset_times=np.arange(env.size) * HOP / sr,
    )
    log.info(
        "rhythm: %.2f BPM (%s, %s) %s, %d bars, swing %.3f, grid dev %.1f ms",
        bpm, method, estimate.confidence_label, time_signature, len(downbeats), swing, deviation,
    )
    return analysis
