"""Loudness metering to ITU-R BS.1770-4 / EBU R128.

This is a from-scratch implementation of the K-weighted gated loudness
algorithm, so RETRACK does not need ``pyloudnorm`` (which is fine, but is one
more dependency for something that is ~120 lines of well-specified filtering).

Why it matters for reverse engineering
--------------------------------------
Integrated loudness, loudness range (LRA) and true peak together fingerprint
the *mastering* stage: a track at -6 LUFS with 3 dB LRA and +1.5 dBTP was
smashed by a limiter; the same track at -12 LUFS with 9 dB LRA was not. That
inference is one of the strongest signals RETRACK has for reconstructing the
master-bus chain.

References
----------
- ITU-R BS.1770-4, "Algorithms to measure audio programme loudness and
  true-peak audio level" (2015).
- EBU Tech 3341 (meters) and EBU Tech 3342 (loudness range).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from retrack.audio.dsp import lin_to_db

_EPS = 1e-12

#: Absolute gate, in LKFS, from BS.1770-4.
ABSOLUTE_GATE = -70.0
#: Relative gate offset below the ungated mean.
RELATIVE_GATE_OFFSET = -10.0

#: Per-channel weights: L, R, C get 1.0; surrounds get +1.5 dB.
_CHANNEL_WEIGHTS = (1.0, 1.0, 1.0, 1.41, 1.41)


# ---------------------------------------------------------------------------
# K-weighting
# ---------------------------------------------------------------------------


def _k_weighting_coeffs(sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two-stage K-weighting filter, bilinear-transformed to *sr*.

    BS.1770 specifies coefficients at 48 kHz. Rather than hard-coding those and
    being wrong at 44.1 kHz, we derive both stages analytically from the
    specified analogue prototypes.
    """
    # Stage 1: high-frequency shelving ("head effect"), +4 dB above ~1.5 kHz.
    f0 = 1681.974450955533
    gain_db = 3.999843853973347
    q = 0.7071752369554196

    k = np.tan(np.pi * f0 / sr)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh**0.4996667741545416
    denom = 1.0 + k / q + k * k
    b_shelf = np.array([
        (vh + vb * k / q + k * k) / denom,
        2.0 * (k * k - vh) / denom,
        (vh - vb * k / q + k * k) / denom,
    ])
    a_shelf = np.array([
        1.0,
        2.0 * (k * k - 1.0) / denom,
        (1.0 - k / q + k * k) / denom,
    ])

    # Stage 2: RLB high-pass, -3 dB at ~38 Hz.
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = np.tan(np.pi * f0_hp / sr)
    denom_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
    # BS.1770 specifies a unity-numerator RLB high-pass: b stays [1, -2, 1].
    b_hp = np.array([1.0, -2.0, 1.0])
    a_hp = np.array([
        1.0,
        2.0 * (k_hp * k_hp - 1.0) / denom_hp,
        (1.0 - k_hp / q_hp + k_hp * k_hp) / denom_hp,
    ])

    return b_shelf, a_shelf, b_hp, a_hp


def k_weight(samples: np.ndarray, sr: int) -> np.ndarray:
    """Apply BS.1770 K-weighting to ``(channels, frames)`` audio."""
    b1, a1, b2, a2 = _k_weighting_coeffs(sr)
    stage1 = signal.lfilter(b1, a1, samples, axis=-1)
    return signal.lfilter(b2, a2, stage1, axis=-1)


# ---------------------------------------------------------------------------
# Gated loudness
# ---------------------------------------------------------------------------


def _block_loudness(
    weighted: np.ndarray, sr: int, block_s: float, overlap: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mean-square per gating block, and the block loudness in LKFS."""
    block_len = int(round(block_s * sr))
    hop = max(1, int(round(block_len * (1.0 - overlap))))
    channels, frames = weighted.shape
    if frames < block_len:
        # Too short to gate properly: treat the whole thing as one block.
        block_len, hop = frames, frames
    if block_len <= 0:
        return np.array([]), np.array([])

    n_blocks = 1 + (frames - block_len) // hop
    if n_blocks <= 0:
        return np.array([]), np.array([])

    weights = np.array(
        [_CHANNEL_WEIGHTS[min(i, len(_CHANNEL_WEIGHTS) - 1)] for i in range(channels)]
    )

    squared = np.square(weighted.astype(np.float64))
    # Cumulative sums make the block means O(n) instead of O(n * block_len).
    cumulative = np.concatenate([np.zeros((channels, 1)), np.cumsum(squared, axis=1)], axis=1)
    starts = np.arange(n_blocks) * hop
    ends = starts + block_len
    means = (cumulative[:, ends] - cumulative[:, starts]) / block_len  # (ch, n_blocks)

    power = (weights[:, None] * means).sum(axis=0)
    loudness = -0.691 + 10.0 * np.log10(np.maximum(power, _EPS))
    return power, loudness


def _gated_loudness(power: np.ndarray, loudness: np.ndarray) -> float:
    """Two-stage gating from BS.1770-4."""
    if power.size == 0:
        return float("-inf")

    above_absolute = loudness > ABSOLUTE_GATE
    if not above_absolute.any():
        return float("-inf")

    ungated_mean = power[above_absolute].mean()
    relative_gate = -0.691 + 10.0 * np.log10(max(ungated_mean, _EPS)) + RELATIVE_GATE_OFFSET

    keep = above_absolute & (loudness > relative_gate)
    if not keep.any():
        keep = above_absolute

    return float(-0.691 + 10.0 * np.log10(max(power[keep].mean(), _EPS)))


def _loudness_range(short_term: np.ndarray) -> float:
    """EBU Tech 3342 loudness range: 10th-95th percentile of gated 3 s blocks."""
    if short_term.size < 2:
        return 0.0
    above_absolute = short_term[short_term > ABSOLUTE_GATE]
    if above_absolute.size < 2:
        return 0.0
    # Relative gate for LRA is -20 LU (not -10).
    mean_power = np.mean(10.0 ** (above_absolute / 10.0))
    relative = 10.0 * np.log10(max(mean_power, _EPS)) - 20.0
    gated = above_absolute[above_absolute > relative]
    if gated.size < 2:
        return 0.0
    return float(np.percentile(gated, 95) - np.percentile(gated, 10))


def true_peak(samples: np.ndarray, sr: int, oversample: int = 4) -> float:
    """True-peak in dBTP.

    Inter-sample peaks are what actually clip a consumer DAC. BS.1770 requires
    4x oversampling at 44.1/48 kHz.
    """
    if samples.size == 0:
        return float("-inf")
    if sr >= 96000:
        oversample = 2
    try:
        upsampled = signal.resample_poly(samples, oversample, 1, axis=-1)
    except Exception:
        upsampled = samples
    return float(lin_to_db(np.max(np.abs(upsampled))))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LoudnessReport:
    integrated_lufs: float
    loudness_range_lu: float
    true_peak_dbtp: float
    sample_peak_dbfs: float
    #: Momentary (400 ms) loudness series and its time axis.
    momentary_lufs: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    momentary_times: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    #: Short-term (3 s) loudness series.
    short_term_lufs: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    short_term_times: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    crest_db: float = 0.0
    #: Estimated dynamic range in the DR-meter sense (top 20% RMS vs peak).
    dr_value: float = 0.0

    @property
    def max_momentary(self) -> float:
        return float(self.momentary_lufs.max()) if self.momentary_lufs.size else float("-inf")

    @property
    def max_short_term(self) -> float:
        return float(self.short_term_lufs.max()) if self.short_term_lufs.size else float("-inf")

    @property
    def headroom_to_streaming(self) -> float:
        """LU above the -14 LUFS streaming target — i.e. how much they'll turn you down."""
        return self.integrated_lufs - (-14.0)

    def mastering_verdict(self) -> tuple[str, str]:
        """``(label, explanation)`` describing the mastering intent.

        These thresholds come from the loudness-war literature and from
        published platform targets; they are heuristics, not measurements, and
        the report labels them as such.
        """
        li, lra, tp = self.integrated_lufs, self.loudness_range_lu, self.true_peak_dbtp
        if li > -6.0:
            label = "hyper-compressed"
            why = (
                f"{li:.1f} LUFS integrated with only {lra:.1f} LU of range. This is club/festival "
                "master territory — brutal limiting, almost no macro-dynamics left."
            )
        elif li > -9.0:
            label = "loud club master"
            why = (
                f"{li:.1f} LUFS with {lra:.1f} LU range — typical of a modern EDM/techno master "
                "aimed at a big system rather than at streaming."
            )
        elif li > -13.0:
            label = "modern streaming-loud"
            why = (
                f"{li:.1f} LUFS sits above the -14 LUFS streaming target; platforms will turn "
                f"this down by about {self.headroom_to_streaming:.1f} LU."
            )
        elif li > -17.0:
            label = "streaming-normalised"
            why = f"{li:.1f} LUFS is close to the -14 LUFS reference — a considered master."
        else:
            label = "dynamic / unmastered"
            why = (
                f"{li:.1f} LUFS with {lra:.1f} LU of range. Either a deliberately dynamic master "
                "or a mix that never went through mastering."
            )
        if tp > 0.0:
            why += f" True peak is +{tp:.1f} dBTP, which will clip on lossy encoding."
        return label, why

    def summary_lines(self) -> list[str]:
        label, why = self.mastering_verdict()
        return [
            f"Integrated   {self.integrated_lufs:>7.1f} LUFS",
            f"Range (LRA)  {self.loudness_range_lu:>7.1f} LU",
            f"True peak    {self.true_peak_dbtp:>7.1f} dBTP",
            f"Sample peak  {self.sample_peak_dbfs:>7.1f} dBFS",
            f"Crest factor {self.crest_db:>7.1f} dB",
            f"DR value     {self.dr_value:>7.1f}",
            f"Verdict      {label} — {why}",
        ]

    def to_dict(self) -> dict:
        label, why = self.mastering_verdict()
        return {
            "integrated_lufs": round(self.integrated_lufs, 2),
            "loudness_range_lu": round(self.loudness_range_lu, 2),
            "true_peak_dbtp": round(self.true_peak_dbtp, 2),
            "sample_peak_dbfs": round(self.sample_peak_dbfs, 2),
            "max_momentary_lufs": round(self.max_momentary, 2),
            "max_short_term_lufs": round(self.max_short_term, 2),
            "crest_db": round(self.crest_db, 2),
            "dr_value": round(self.dr_value, 2),
            "verdict": label,
            "verdict_explanation": why,
        }


def _dr_value(samples: np.ndarray, sr: int) -> float:
    """Approximate the DR (TT Dynamic Range) meter value.

    Official DR: per channel, RMS of the loudest 20% of 3 s blocks vs the 2nd
    highest peak, then averaged. Widely used by mastering engineers, so worth
    reporting alongside LRA even though it is not a standard.
    """
    block = int(3.0 * sr)
    if samples.shape[1] < block:
        block = samples.shape[1]
    if block <= 0:
        return 0.0
    n_blocks = samples.shape[1] // block
    if n_blocks < 1:
        return 0.0

    values = []
    for ch in samples:
        trimmed = ch[: n_blocks * block].reshape(n_blocks, block).astype(np.float64)
        rms = np.sqrt(np.mean(np.square(trimmed), axis=1))
        top_n = max(1, int(round(n_blocks * 0.2)))
        loudest = np.sort(rms)[-top_n:]
        rms_top = np.sqrt(np.mean(np.square(loudest)))
        peaks = np.sort(np.abs(trimmed).max(axis=1))
        peak2 = peaks[-2] if peaks.size >= 2 else peaks[-1]
        if rms_top > _EPS and peak2 > _EPS:
            values.append(20.0 * np.log10(peak2 / rms_top))
    return float(np.mean(values)) if values else 0.0


def measure_loudness(samples: np.ndarray, sr: int) -> LoudnessReport:
    """Full BS.1770-4 / EBU R128 measurement of ``(channels, frames)`` audio."""
    if samples.ndim == 1:
        samples = samples[np.newaxis, :]
    samples = np.nan_to_num(samples.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    if samples.size == 0:
        return LoudnessReport(float("-inf"), 0.0, float("-inf"), float("-inf"))

    weighted = k_weight(samples, sr)

    # Momentary: 400 ms blocks with 75% overlap (EBU Tech 3341).
    m_power, m_loud = _block_loudness(weighted, sr, 0.400, 0.75)
    # Short-term: 3 s blocks with 90% overlap.
    _, s_loud = _block_loudness(weighted, sr, 3.0, 0.90)

    integrated = _gated_loudness(m_power, m_loud)
    lra = _loudness_range(s_loud)

    m_hop = 0.400 * 0.25
    s_hop = 3.0 * 0.10
    m_times = np.arange(m_loud.size) * m_hop + 0.200
    s_times = np.arange(s_loud.size) * s_hop + 1.5

    sample_peak = float(lin_to_db(np.max(np.abs(samples))))
    tp = true_peak(samples, sr)

    rms = float(np.sqrt(np.mean(np.square(samples))))
    crest = float(20.0 * np.log10(max(np.max(np.abs(samples)), _EPS) / max(rms, _EPS)))

    return LoudnessReport(
        integrated_lufs=integrated,
        loudness_range_lu=lra,
        true_peak_dbtp=tp,
        sample_peak_dbfs=sample_peak,
        momentary_lufs=m_loud.astype(np.float32),
        momentary_times=m_times.astype(np.float32),
        short_term_lufs=s_loud.astype(np.float32),
        short_term_times=s_times.astype(np.float32),
        crest_db=crest,
        dr_value=_dr_value(samples, sr),
    )


def gain_to_target(current_lufs: float, target_lufs: float = -14.0) -> float:
    """Linear gain that moves *current_lufs* to *target_lufs*."""
    if not np.isfinite(current_lufs):
        return 1.0
    return float(10.0 ** ((target_lufs - current_lufs) / 20.0))
