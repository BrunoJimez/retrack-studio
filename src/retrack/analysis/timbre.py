"""Timbre description, genre hints and the similarity embedding.

The embedding produced here is what the authorship module compares tracks
with, so it has to be stable under things that do not change a track's
identity (level, mild EQ, a different master) and sensitive to things that do
(instrumentation, sound design, production era).
"""

from __future__ import annotations

import numpy as np

from retrack.analysis.features import TimbreAnalysis
from retrack.audio.dsp import STANDARD_BANDS
from retrack.logging_setup import get_logger

log = get_logger(__name__)

HOP = 512


# ---------------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------------


def describe_timbre(
    centroid: float, rolloff: float, flatness: float, band_balance: dict[str, float], width: float
) -> list[str]:
    """Plain-language adjectives for the sound. Feeds reports and the AI advisor."""
    words: list[str] = []

    if centroid < 900:
        words.append("dark")
    elif centroid < 1800:
        words.append("warm")
    elif centroid < 3200:
        words.append("balanced")
    elif centroid < 5000:
        words.append("bright")
    else:
        words.append("harsh")

    low = band_balance.get("sub", 0.0) + band_balance.get("bass", 0.0)
    high = band_balance.get("presence", 0.0) + band_balance.get("air", 0.0)
    if low > 0.45:
        words.append("bass-heavy")
    elif low < 0.18:
        words.append("thin")
    if high > 0.22:
        words.append("airy")
    elif high < 0.05:
        words.append("dull")

    if flatness > 0.35:
        words.append("noisy")
    elif flatness < 0.06:
        words.append("tonal")

    if width > 0.35:
        words.append("wide")
    elif width < 0.08:
        words.append("narrow")

    return words


# ---------------------------------------------------------------------------
# Genre
# ---------------------------------------------------------------------------

#: Coarse genre profiles keyed on features this program measures reliably.
#: Deliberately simple and transparent — a trained classifier would be more
#: accurate but would need weights, a download and a licence, and the value
#: here is a *hint* in the report, not a decision anything depends on.
_GENRE_RULES: tuple[tuple[str, dict], ...] = (
    ("techno", {"bpm": (125, 150), "low": (0.28, 0.75), "flat": (0.05, 0.5),
                "four_floor": True, "bright": (1000, 4000)}),
    ("tech house", {"bpm": (120, 132), "low": (0.25, 0.65), "flat": (0.05, 0.45),
                    "four_floor": True, "bright": (1200, 4200)}),
    ("house", {"bpm": (118, 128), "low": (0.22, 0.6), "flat": (0.03, 0.4),
               "four_floor": True, "bright": (1000, 3800)}),
    ("deep house", {"bpm": (115, 125), "low": (0.25, 0.7), "flat": (0.02, 0.3),
                    "four_floor": True, "bright": (700, 2600)}),
    ("trance", {"bpm": (132, 145), "low": (0.2, 0.55), "flat": (0.03, 0.35),
                "four_floor": True, "bright": (1500, 4500)}),
    ("drum & bass", {"bpm": (165, 185), "low": (0.25, 0.7), "flat": (0.05, 0.5),
                     "four_floor": False, "bright": (1200, 4500)}),
    ("dubstep", {"bpm": (135, 150), "low": (0.35, 0.8), "flat": (0.08, 0.6),
                 "four_floor": False, "bright": (900, 4000)}),
    ("hip hop", {"bpm": (78, 105), "low": (0.3, 0.75), "flat": (0.03, 0.45),
                 "four_floor": False, "bright": (700, 3200)}),
    ("ambient", {"bpm": (50, 110), "low": (0.05, 0.45), "flat": (0.01, 0.3),
                 "four_floor": False, "bright": (500, 3000)}),
    ("pop", {"bpm": (95, 130), "low": (0.15, 0.5), "flat": (0.02, 0.35),
             "four_floor": False, "bright": (1200, 4000)}),
)


def guess_genre(
    bpm: float,
    band_balance: dict[str, float],
    flatness: float,
    centroid: float,
    groove_name: str,
) -> list[tuple[str, float]]:
    """Rank genre hypotheses. Returns ``[(name, probability), ...]``."""
    low = band_balance.get("sub", 0.0) + band_balance.get("bass", 0.0)
    four_floor = "four-on-the-floor" in groove_name

    scores: list[tuple[str, float]] = []
    for name, rule in _GENRE_RULES:
        score = 0.0
        bpm_low, bpm_high = rule["bpm"]
        if bpm_low <= bpm <= bpm_high:
            score += 1.0
        else:
            distance = min(abs(bpm - bpm_low), abs(bpm - bpm_high))
            score += max(0.0, 1.0 - distance / 25.0)

        for key, value in (("low", low), ("flat", flatness), ("bright", centroid)):
            lo, hi = rule[key]
            if lo <= value <= hi:
                score += 0.6
            else:
                span = max(hi - lo, 1e-6)
                distance = min(abs(value - lo), abs(value - hi)) / span
                score += max(0.0, 0.6 - distance * 0.6)

        if rule["four_floor"] == four_floor:
            score += 0.8

        scores.append((name, score))

    total = sum(s for _, s in scores) or 1.0
    ranked = sorted(((n, s / total) for n, s in scores), key=lambda item: item[1], reverse=True)
    return ranked[:5]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def analyze_timbre(
    y: np.ndarray,
    sr: int,
    *,
    stereo_width: float = 0.0,
    bpm: float = 0.0,
    groove_name: str = "",
) -> tuple[TimbreAnalysis, list[tuple[str, float]]]:
    """Compute timbre features. Returns ``(analysis, genre_ranking)``."""
    import librosa

    analysis = TimbreAnalysis()
    if y.size == 0:
        return analysis, []

    spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    analysis.spectral_centroid_hz = float(
        np.mean(librosa.feature.spectral_centroid(S=spec, sr=sr))
    )
    analysis.spectral_bandwidth_hz = float(
        np.mean(librosa.feature.spectral_bandwidth(S=spec, sr=sr))
    )
    analysis.spectral_rolloff_hz = float(
        np.mean(librosa.feature.spectral_rolloff(S=spec, sr=sr, roll_percent=0.85))
    )
    analysis.spectral_flatness = float(np.mean(librosa.feature.spectral_flatness(S=spec)))
    analysis.zero_crossing_rate = float(np.mean(librosa.feature.zero_crossing_rate(y)))

    magnitude = spec.mean(axis=1)
    total = max(magnitude.sum(), 1e-9)
    analysis.band_balance = {
        name: float(magnitude[(freqs >= low) & (freqs < high)].sum() / total)
        for name, low, high in STANDARD_BANDS
    }

    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(spec**2), n_mfcc=20)
    analysis.mfcc_mean = mfcc.mean(axis=1).astype(np.float32)
    analysis.mfcc_std = mfcc.std(axis=1).astype(np.float32)

    # ---- similarity embedding --------------------------------------------
    # MFCC statistics plus the band profile, with the first MFCC coefficient
    # dropped: it encodes overall loudness, which must not influence whether
    # two tracks are judged similar.
    chroma = librosa.feature.chroma_stft(S=spec, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=spec, sr=sr)
    embedding = np.concatenate([
        analysis.mfcc_mean[1:],
        analysis.mfcc_std[1:],
        contrast.mean(axis=1),
        np.sort(chroma.mean(axis=1))[::-1],  # sorted → key-invariant
        np.array(list(analysis.band_balance.values())),
    ]).astype(np.float32)
    norm = np.linalg.norm(embedding)
    analysis.embedding = embedding / norm if norm > 1e-9 else embedding

    analysis.descriptors = describe_timbre(
        analysis.spectral_centroid_hz,
        analysis.spectral_rolloff_hz,
        analysis.spectral_flatness,
        analysis.band_balance,
        stereo_width,
    )

    genre = guess_genre(
        bpm, analysis.band_balance, analysis.spectral_flatness,
        analysis.spectral_centroid_hz, groove_name,
    )

    log.info(
        "timbre: %s | centroid %.0f Hz, flatness %.3f | genre guess %s",
        ", ".join(analysis.descriptors),
        analysis.spectral_centroid_hz,
        analysis.spectral_flatness,
        genre[0][0] if genre else "?",
    )
    return analysis, genre


def energy_level(band_balance: dict[str, float], onset_rate: float, loudness: float) -> float:
    """A 0-1 "how much does this bang" figure for setlist planning."""
    low = band_balance.get("sub", 0.0) + band_balance.get("bass", 0.0)
    high = band_balance.get("presence", 0.0) + band_balance.get("air", 0.0)
    loudness_term = float(np.clip((loudness + 24.0) / 16.0, 0.0, 1.0)) if np.isfinite(loudness) else 0.5
    density = float(np.clip(onset_rate / 9.0, 0.0, 1.0))
    return float(np.clip(0.35 * loudness_term + 0.30 * density + 0.20 * low + 0.15 * high, 0.0, 1.0))
