"""Mix and mastering forensics.

This module answers the questions a producer asks when they hear a track and
want to know how it was put together: how loud is it and how was it made that
loud, how wide is the stereo image and where, what is on the master bus, is
the bass sidechained to the kick and how hard, was this bounced from a lossy
source.

Every finding is an :class:`EffectGuess` carrying the evidence that produced
it, because a claim like "there is a reverb on this" is only useful if the
user can see *why* the program thinks so and disagree.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal

from retrack.analysis.features import EffectGuess, MixAnalysis
from retrack.audio.dsp import STANDARD_BANDS
from retrack.audio.io import AudioBuffer
from retrack.audio.loudness import measure_loudness
from retrack.logging_setup import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Stereo
# ---------------------------------------------------------------------------


def stereo_metrics(buffer: AudioBuffer) -> tuple[float, float, dict[str, float]]:
    """Return ``(width, correlation, width_per_band)``.

    Correlation near +1 means mono-compatible; near 0 means very wide;
    negative means the channels partially cancel, which collapses to silence
    on a mono club system — a genuine defect worth flagging.
    """
    if buffer.channels < 2:
        return 0.0, 1.0, {}

    left, right = buffer.stereo()
    mid, side = buffer.mid_side()

    mid_rms = float(np.sqrt(np.mean(mid**2)))
    side_rms = float(np.sqrt(np.mean(side**2)))
    width = float(side_rms / max(mid_rms + side_rms, 1e-9))

    if left.std() > 1e-9 and right.std() > 1e-9:
        correlation = float(np.corrcoef(left, right)[0, 1])
    else:
        correlation = 1.0

    # Per-band width: reveals a "mono below 120 Hz" mastering decision, which
    # is close to universal on club masters and a strong fingerprint.
    per_band: dict[str, float] = {}
    n_fft = 4096
    freqs = np.fft.rfftfreq(n_fft, 1.0 / buffer.sr)
    take = min(mid.size, buffer.sr * 60)
    mid_spec = np.abs(scipy_signal.stft(mid[:take], nperseg=n_fft)[2]).mean(axis=1)
    side_spec = np.abs(scipy_signal.stft(side[:take], nperseg=n_fft)[2]).mean(axis=1)
    freqs = np.linspace(0, buffer.sr / 2, mid_spec.size)

    for name, low, high in STANDARD_BANDS:
        mask = (freqs >= low) & (freqs < high)
        if not mask.any():
            continue
        m = float(mid_spec[mask].sum())
        s = float(side_spec[mask].sum())
        per_band[name] = float(s / max(m + s, 1e-9))

    return width, correlation, per_band


# ---------------------------------------------------------------------------
# Spectral tilt and codec forensics
# ---------------------------------------------------------------------------


def spectral_tilt(y: np.ndarray, sr: int) -> float:
    """Slope of the long-term average spectrum, in dB per octave.

    Pink noise is -3 dB/octave. Modern club masters sit around -3 to -4.5;
    a value near -6 reads dark, near -1.5 reads bright and harsh.
    """
    n_fft = 8192
    take = min(y.size, sr * 120)
    freqs, psd = scipy_signal.welch(y[:take], sr, nperseg=n_fft)
    mask = (freqs >= 50.0) & (freqs <= min(16000.0, sr / 2 - 100))
    if mask.sum() < 8:
        return 0.0
    log_freq = np.log2(freqs[mask])
    log_power = 10.0 * np.log10(np.maximum(psd[mask], 1e-20))
    slope, _ = np.polyfit(log_freq, log_power, 1)
    return float(slope)


def detect_lossy_cutoff(y: np.ndarray, sr: int) -> tuple[float | None, str | None]:
    """Find the brick-wall a lossy codec leaves at the top of the spectrum.

    MP3 and AAC discard everything above a cutoff that depends on the bitrate.
    A sharp, sustained drop to the noise floor at 15-16 kHz is the signature of
    a 128 kbps MP3; 19-20 kHz suggests 320 kbps or AAC. This matters for
    reverse engineering because it tells you whether you are analysing the
    master or a compressed copy — and analysing a copy caps how much of the
    high end you can trust.
    """
    n_fft = 8192
    take = min(y.size, sr * 120)
    if take < n_fft * 2:
        return None, None
    freqs, psd = scipy_signal.welch(y[:take], sr, nperseg=n_fft)
    db = 10.0 * np.log10(np.maximum(psd, 1e-20))

    usable = freqs < sr / 2 - 500
    freqs, db = freqs[usable], db[usable]
    if freqs.size < 32:
        return None, None

    reference = float(np.percentile(db[(freqs > 500) & (freqs < 5000)], 50))
    # Walk down from Nyquist looking for where the level recovers to within
    # 35 dB of the midrange; that boundary is the cutoff.
    floor = reference - 35.0
    above = db > floor
    if above.all() or not above.any():
        return None, None

    index = int(np.max(np.nonzero(above)[0]))
    cutoff = float(freqs[index])
    if cutoff > sr / 2 * 0.94 or cutoff < 8000:
        return None, None

    # Require the drop to be *sharp* — a gentle roll-off is a mixing choice,
    # not a codec.
    after = db[freqs > cutoff]
    if after.size < 4 or float(np.mean(after)) > floor - 8.0:
        return None, None

    if cutoff < 16500:
        guess = "MP3 ≤128 kbps or heavily compressed source"
    elif cutoff < 19000:
        guess = "MP3 ~192 kbps / AAC ~160 kbps"
    elif cutoff < 20500:
        guess = "MP3 320 kbps / AAC 256 kbps"
    else:
        guess = "lossless or very high bitrate"
    return cutoff, guess


def infer_bit_depth(y: np.ndarray) -> int | None:
    """Guess the source bit depth from the quantisation step of quiet passages."""
    if y.size == 0:
        return None
    quiet = y[np.abs(y) < np.percentile(np.abs(y), 5)]
    if quiet.size < 1000:
        return None
    unique = np.unique(np.abs(quiet))
    unique = unique[unique > 0]
    if unique.size < 2:
        return None
    step = float(np.min(np.diff(np.sort(unique)[:200])))
    if step <= 0:
        return None
    bits = int(round(-np.log2(step)))
    return bits if 8 <= bits <= 32 else None


# ---------------------------------------------------------------------------
# Sidechain
# ---------------------------------------------------------------------------


def detect_sidechain(
    target: np.ndarray,
    trigger_times: np.ndarray,
    sr: int,
    *,
    name: str = "bass",
    source: str = "kick",
) -> dict | None:
    """Measure kick-triggered ducking on *target*.

    Averages the target's envelope over a window following every trigger. If
    the level dips right after the trigger and recovers, that is sidechain
    compression, and the shape of the recovery gives the release time.

    This is one of the most valuable things the program can recover: pumping
    is the defining production technique of most modern dance music, and the
    depth and release are exactly the parameters a learner needs.
    """
    if trigger_times.size < 8 or target.size == 0:
        return None

    frame, hop = 512, 128
    n_frames = max(1, (target.size - frame) // hop + 1)
    starts = np.arange(n_frames) * hop
    power = np.concatenate([[0.0], np.cumsum(target.astype(np.float64) ** 2)])
    rms = np.sqrt((power[np.minimum(starts + frame, target.size)] - power[starts]) / frame)
    envelope = 20.0 * np.log10(np.maximum(rms, 1e-9))

    frame_rate = sr / hop
    window_frames = int(0.55 * frame_rate)
    if window_frames < 8:
        return None

    stacked = []
    for t in trigger_times:
        index = int(t * frame_rate)
        if index < 0 or index + window_frames >= envelope.size:
            continue
        stacked.append(envelope[index : index + window_frames])
    if len(stacked) < 8:
        return None

    average = np.mean(np.stack(stacked), axis=0)
    baseline = float(np.percentile(average, 90))
    minimum = float(average.min())
    depth = baseline - minimum

    if depth < 2.0:
        return None

    dip_index = int(np.argmin(average))
    # Release: time from the dip to 90% recovery.
    recovery_target = minimum + depth * 0.9
    after = average[dip_index:]
    recovered = np.nonzero(after >= recovery_target)[0]
    release_ms = (
        float(recovered[0] / frame_rate * 1000.0) if recovered.size else
        float(window_frames / frame_rate * 1000.0)
    )
    attack_ms = float(dip_index / frame_rate * 1000.0)

    return {
        "source": source,
        "target": name,
        "depth_db": round(depth, 2),
        "attack_ms": round(attack_ms, 1),
        "release_ms": round(release_ms, 1),
        "confidence": round(float(np.clip(depth / 12.0, 0.15, 0.95)), 3),
        "shape": [round(float(v - baseline), 2) for v in average[::4]],
    }


# ---------------------------------------------------------------------------
# Effect inference
# ---------------------------------------------------------------------------


def estimate_reverb(y: np.ndarray, sr: int) -> EffectGuess | None:
    """Estimate reverb decay from the tail after loud transients.

    Uses a Schroeder-style backward integration on the decay following strong
    onsets, averaged over many of them. Returns an RT60-like figure.
    """
    from retrack.analysis.rhythm import detect_onsets, onset_envelope

    env, _ = onset_envelope(y, sr)
    onsets = detect_onsets(env, sr, delta=0.15)
    if onsets.size < 6:
        return None

    window = int(0.9 * sr)
    decays = []
    for t in onsets[:120]:
        start = int(t * sr)
        if start + window >= y.size:
            continue
        segment = y[start : start + window].astype(np.float64)
        # Only use segments where nothing else starts, so we measure a tail.
        following = onsets[(onsets > t + 0.05) & (onsets < t + 0.9)]
        if following.size:
            continue
        energy = segment**2
        schroeder = np.cumsum(energy[::-1])[::-1]
        db = 10.0 * np.log10(np.maximum(schroeder / max(schroeder[0], 1e-12), 1e-12))
        # Fit the -5 dB to -25 dB region and extrapolate to -60.
        try:
            lo = int(np.nonzero(db <= -5.0)[0][0])
            hi = int(np.nonzero(db <= -25.0)[0][0])
        except IndexError:
            continue
        if hi <= lo + 8:
            continue
        times = np.arange(lo, hi) / sr
        slope, _ = np.polyfit(times, db[lo:hi], 1)
        if slope < -1e-6:
            decays.append(-60.0 / slope)

    if len(decays) < 4:
        return None

    rt60 = float(np.median(decays))
    if rt60 < 0.10 or rt60 > 12.0:
        return None

    if rt60 < 0.4:
        character = "room / short plate"
    elif rt60 < 1.2:
        character = "hall / medium plate"
    else:
        character = "large hall or long ambience"

    return EffectGuess(
        name="reverb",
        confidence=float(np.clip(0.3 + len(decays) / 60.0, 0.2, 0.85)),
        parameters={"rt60_s": round(rt60, 3), "character": character},
        evidence=(
            f"Schroeder backward integration over {len(decays)} isolated decays "
            f"gives RT60 ≈ {rt60:.2f} s"
        ),
        order=3,
    )


def estimate_delay(y: np.ndarray, sr: int, bpm: float) -> EffectGuess | None:
    """Find a rhythmic echo by autocorrelating the amplitude envelope."""
    from retrack.audio.dsp import autocorrelate, rms_envelope

    envelope = rms_envelope(y, 1024, 256)
    if envelope.size < 64:
        return None
    frame_rate = sr / 256
    max_lag = int(2.0 * frame_rate)
    acf = autocorrelate(envelope.astype(np.float64), min(max_lag, envelope.size - 1))

    # Ignore the beat period itself and its multiples; we want an echo that is
    # a *subdivision*, which is how delays are set in practice.
    if bpm <= 0:
        return None
    beat = 60.0 / bpm
    candidates = {
        "1/16": beat / 4, "1/8": beat / 2, "1/8 dotted": beat * 0.75,
        "1/4": beat, "1/4 dotted": beat * 1.5, "1/2": beat * 2,
    }

    best_name, best_score, best_time = None, 0.0, 0.0
    for label, delay_time in candidates.items():
        lag = int(delay_time * frame_rate)
        if lag < 2 or lag >= acf.size:
            continue
        score = float(acf[lag])
        if score > best_score:
            best_name, best_score, best_time = label, score, delay_time

    if best_name is None or best_score < 0.22:
        return None

    return EffectGuess(
        name="delay",
        confidence=float(np.clip(best_score, 0.2, 0.9)),
        parameters={
            "time_s": round(best_time, 4),
            "sync": best_name,
            "feedback_estimate": round(float(np.clip(best_score, 0.0, 0.85)), 3),
        },
        evidence=(
            f"envelope autocorrelation peaks at {best_time * 1000:.0f} ms "
            f"({best_name} at {bpm:.1f} BPM), r={best_score:.2f}"
        ),
        order=4,
    )


def estimate_saturation(y: np.ndarray) -> EffectGuess | None:
    """Detect waveshaping from the amplitude distribution.

    Clean audio has a roughly Laplacian amplitude histogram. Saturation and
    limiting flatten the peak region, which shows up as negative excess
    kurtosis and a build-up of samples close to the maximum.
    """
    if y.size < 1000:
        return None
    x = y.astype(np.float64)
    peak = float(np.max(np.abs(x)))
    if peak < 1e-6:
        return None
    normalised = x / peak

    variance = float(np.var(normalised))
    if variance < 1e-12:
        return None
    kurtosis = float(np.mean(normalised**4) / variance**2) - 3.0

    near_peak = float(np.mean(np.abs(normalised) > 0.95))
    clipped = int(np.sum(np.abs(normalised) > 0.999))

    if kurtosis > -0.4 and near_peak < 0.004:
        return None

    if near_peak > 0.02 or kurtosis < -1.0:
        character, confidence = "hard limiting / clipping", 0.8
    elif near_peak > 0.008:
        character, confidence = "brickwall limiter", 0.65
    else:
        character, confidence = "soft saturation", 0.45

    return EffectGuess(
        name="saturation/limiting",
        confidence=confidence,
        parameters={
            "character": character,
            "excess_kurtosis": round(kurtosis, 3),
            "samples_near_peak_pct": round(near_peak * 100, 3),
            "clipped_samples": clipped,
        },
        evidence=(
            f"{near_peak * 100:.2f}% of samples sit above 95% of peak and excess "
            f"kurtosis is {kurtosis:.2f} (a clean signal is near 0 with <0.4% near peak)"
        ),
        order=8,
    )


def estimate_eq(y: np.ndarray, sr: int) -> list[EffectGuess]:
    """Spot obvious filtering: a high-pass, a low-pass, or a big shelf."""
    guesses: list[EffectGuess] = []
    n_fft = 8192
    take = min(y.size, sr * 90)
    if take < n_fft * 2:
        return guesses
    freqs, psd = scipy_signal.welch(y[:take], sr, nperseg=n_fft)
    db = 10.0 * np.log10(np.maximum(psd, 1e-20))
    reference = float(np.percentile(db[(freqs > 300) & (freqs < 4000)], 50))

    # High-pass: where does the low end come up to within 12 dB of the midrange?
    low_mask = freqs < 300
    if low_mask.sum() > 8:
        low_db = db[low_mask]
        low_freqs = freqs[low_mask]
        below = low_freqs[low_db < reference - 12.0]
        if below.size and below.max() > 20.0:
            cutoff = float(below.max())
            if cutoff > 25.0:
                guesses.append(
                    EffectGuess(
                        name="high-pass filter",
                        confidence=0.6,
                        parameters={"cutoff_hz": round(cutoff, 1)},
                        evidence=(
                            f"long-term spectrum is more than 12 dB down below "
                            f"{cutoff:.0f} Hz relative to the midrange"
                        ),
                        order=1,
                    )
                )
    return guesses


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def analyze_mix(
    buffer: AudioBuffer,
    *,
    stems: dict[str, np.ndarray] | None = None,
    kick_times: np.ndarray | None = None,
    bpm: float = 0.0,
) -> MixAnalysis:
    """Full mix and mastering analysis."""
    mono = buffer.mono()
    analysis = MixAnalysis()

    # ---- loudness ---------------------------------------------------------
    try:
        loudness = measure_loudness(buffer.samples, buffer.sr)
        analysis.loudness = loudness.to_dict()
    except Exception as exc:
        log.warning("loudness measurement failed: %s", exc)
        loudness = None

    # ---- stereo -----------------------------------------------------------
    analysis.stereo_width, analysis.phase_correlation, analysis.width_per_band = (
        stereo_metrics(buffer)
    )

    # ---- spectrum ---------------------------------------------------------
    analysis.spectral_tilt_db_oct = spectral_tilt(mono, buffer.sr)
    analysis.lossy_cutoff_hz, analysis.codec_guess = detect_lossy_cutoff(mono, buffer.sr)
    analysis.inferred_bit_depth = infer_bit_depth(mono)
    analysis.dc_offset = float(np.mean(mono))
    analysis.clipping_samples = int(np.sum(np.abs(mono) > 0.999))

    # ---- master chain -----------------------------------------------------
    chain: list[EffectGuess] = []
    chain.extend(estimate_eq(mono, buffer.sr))

    saturation = estimate_saturation(mono)
    if saturation:
        chain.append(saturation)

    if loudness is not None and np.isfinite(loudness.integrated_lufs):
        label, why = loudness.mastering_verdict()
        chain.append(
            EffectGuess(
                name="mastering loudness",
                confidence=0.9,
                parameters={
                    "integrated_lufs": round(loudness.integrated_lufs, 2),
                    "loudness_range_lu": round(loudness.loudness_range_lu, 2),
                    "true_peak_dbtp": round(loudness.true_peak_dbtp, 2),
                    "verdict": label,
                },
                evidence=why,
                order=9,
            )
        )

    if analysis.width_per_band:
        low_width = analysis.width_per_band.get("sub", 0.0) + analysis.width_per_band.get(
            "bass", 0.0
        )
        high_width = analysis.width_per_band.get("presence", 0.0) + analysis.width_per_band.get(
            "air", 0.0
        )
        if low_width < 0.10 and high_width > 0.25:
            chain.append(
                EffectGuess(
                    name="stereo width / bass mono",
                    confidence=0.7,
                    parameters={
                        "low_width": round(low_width, 3),
                        "high_width": round(high_width, 3),
                    },
                    evidence=(
                        "the low bands are essentially mono while the top is wide — "
                        "the standard club-master treatment (elliptical EQ or a "
                        "mid/side width tool with a low-frequency bypass)"
                    ),
                    order=7,
                )
            )

    if analysis.phase_correlation < 0.2:
        chain.append(
            EffectGuess(
                name="phase warning",
                confidence=0.8,
                parameters={"correlation": round(analysis.phase_correlation, 3)},
                evidence=(
                    f"L/R correlation is {analysis.phase_correlation:.2f}; content will "
                    "partially cancel on a mono system"
                ),
                order=10,
            )
        )

    analysis.master_chain = sorted(chain, key=lambda e: e.order)

    # ---- per-stem chains and sidechain ------------------------------------
    if stems:
        for name, data in stems.items():
            mono_stem = data.mean(axis=0) if data.ndim == 2 else data
            if float(np.max(np.abs(mono_stem))) < 1e-5:
                continue
            stem_chain: list[EffectGuess] = []
            reverb = estimate_reverb(mono_stem, buffer.sr)
            if reverb:
                stem_chain.append(reverb)
            delay = estimate_delay(mono_stem, buffer.sr, bpm)
            if delay:
                stem_chain.append(delay)
            saturation = estimate_saturation(mono_stem)
            if saturation and saturation.confidence > 0.5:
                stem_chain.append(saturation)
            if stem_chain:
                analysis.stem_chains[name] = sorted(stem_chain, key=lambda e: e.order)

        if kick_times is not None and kick_times.size >= 8:
            for name in ("bass", "other", "vocals", "piano", "guitar"):
                if name not in stems:
                    continue
                data = stems[name]
                mono_stem = data.mean(axis=0) if data.ndim == 2 else data
                result = detect_sidechain(
                    mono_stem, kick_times, buffer.sr, name=name, source="kick"
                )
                if result:
                    analysis.sidechain.append(result)

    log.info(
        "mix: width %.2f, correlation %.2f, tilt %.2f dB/oct, %d master-chain items, "
        "%d sidechain links",
        analysis.stereo_width, analysis.phase_correlation, analysis.spectral_tilt_db_oct,
        len(analysis.master_chain), len(analysis.sidechain),
    )
    return analysis
