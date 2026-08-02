"""Sound-design reconstruction: how was this patch made?

The most valuable and the most speculative part of the program. Given an
isolated layer, it estimates the synthesis method, the amplitude envelope, the
filter behaviour and the unison/detune character, and writes a recipe a
producer can follow in any synth.

Confidence here is deliberately capped well below the other analysis modules.
Many different patches produce indistinguishable spectra, so these are
*hypotheses that reproduce what is heard*, not recovered settings. The UI and
the reports present them that way.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal

from retrack.analysis.features import Note, SoundDesignGuess
from retrack.logging_setup import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Envelope
# ---------------------------------------------------------------------------


def estimate_adsr(
    y: np.ndarray, sr: int, note_starts: np.ndarray, *, max_window: float = 1.2
) -> tuple[float, float, float, float]:
    """Average ADSR over many note onsets. Returns ``(a, d, s, r)``."""
    if note_starts.size == 0 or y.size == 0:
        return 0.01, 0.1, 0.7, 0.2

    hop = 64
    window = int(max_window * sr)
    shapes = []
    for start_time in note_starts[:150]:
        start = int(start_time * sr)
        if start + window >= y.size:
            continue
        segment = np.abs(y[start : start + window]).astype(np.float64)
        n = (segment.size - hop) // hop
        if n < 8:
            continue
        envelope = np.array([segment[i * hop : (i + 1) * hop].max() for i in range(n)])
        peak = envelope.max()
        if peak < 1e-6:
            continue
        shapes.append(envelope / peak)

    if not shapes:
        return 0.01, 0.1, 0.7, 0.2

    length = min(len(s) for s in shapes)
    average = np.mean(np.stack([s[:length] for s in shapes]), axis=0)
    frame_time = hop / sr

    peak_index = int(np.argmax(average))
    attack = max(peak_index * frame_time, 1.0 / sr)

    # Sustain: the level the envelope settles at, taken from the flattest
    # stretch after the peak rather than a fixed offset, so short and long
    # notes are both handled.
    after = average[peak_index:]
    if after.size > 8:
        segment_length = max(4, after.size // 4)
        variances = [
            float(np.var(after[i : i + segment_length]))
            for i in range(0, after.size - segment_length)
        ]
        flattest = int(np.argmin(variances)) if variances else 0
        sustain = float(np.mean(after[flattest : flattest + segment_length]))
    else:
        sustain = float(after.mean()) if after.size else 0.7

    # Decay: time from the peak to within 10% of the sustain level.
    decay = 0.1
    target = sustain + (1.0 - sustain) * 0.1
    below = np.nonzero(after <= target)[0]
    if below.size:
        decay = max(float(below[0]) * frame_time, 1.0 / sr)

    # Release: tail slope at the very end of the averaged window.
    release = 0.2
    tail = average[-max(8, average.size // 5) :]
    if tail.size > 4 and tail[0] > 1e-6:
        db = 20.0 * np.log10(np.maximum(tail / tail[0], 1e-6))
        slope, _ = np.polyfit(np.arange(tail.size) * frame_time, db, 1)
        if slope < -1e-6:
            release = float(np.clip(-60.0 / slope, 0.005, 8.0))

    return (
        float(np.clip(attack, 0.0005, 4.0)),
        float(np.clip(decay, 0.001, 4.0)),
        float(np.clip(sustain, 0.0, 1.0)),
        float(np.clip(release, 0.005, 8.0)),
    )


# ---------------------------------------------------------------------------
# Spectrum-based inference
# ---------------------------------------------------------------------------


def harmonic_profile(y: np.ndarray, sr: int, fundamental: float) -> np.ndarray:
    """Relative level of the first 12 harmonics of *fundamental*."""
    if fundamental <= 0 or y.size < 2048:
        return np.zeros(12)
    n_fft = 16384
    take = min(y.size, n_fft * 4)
    freqs, psd = scipy_signal.welch(y[:take], sr, nperseg=min(n_fft, take))
    levels = np.zeros(12)
    for h in range(1, 13):
        target = fundamental * h
        if target >= sr / 2:
            break
        index = int(np.argmin(np.abs(freqs - target)))
        # Take the local maximum, so slight tuning error does not zero it out.
        lo, hi = max(0, index - 3), min(freqs.size, index + 4)
        levels[h - 1] = float(psd[lo:hi].max())
    peak = levels.max()
    return levels / peak if peak > 1e-20 else levels


def classify_synthesis(profile: np.ndarray, flatness: float, inharmonicity: float) -> tuple[str, float]:
    """Guess the synthesis method from the harmonic series shape.

    The reasoning:
    * A **saw** has every harmonic falling as 1/n — the classic subtractive shape.
    * A **square/pulse** has only odd harmonics.
    * **FM** produces a wide, non-monotonic series with strong high partials
      and often inharmonic content.
    * **Wavetable** sits between: rich but structured, frequently with a
      formant-like bump partway up.
    * A **sample** of an acoustic source has an irregular series plus noise.
    """
    if profile.sum() < 1e-9:
        return "unknown", 0.1

    odd = profile[0::2].sum()
    even = profile[1::2].sum()
    odd_ratio = odd / max(odd + even, 1e-9)

    # How closely does the series follow 1/n?
    ideal = np.array([1.0 / (i + 1) for i in range(profile.size)])
    ideal = ideal / ideal.max()
    saw_fit = float(np.corrcoef(profile, ideal)[0, 1]) if profile.std() > 1e-9 else 0.0

    monotonic = float(np.mean(np.diff(profile) <= 0.02))
    high_energy = float(profile[6:].sum() / max(profile.sum(), 1e-9))

    if inharmonicity > 0.25 and high_energy > 0.2:
        return "fm", float(np.clip(0.35 + inharmonicity, 0.2, 0.75))
    if odd_ratio > 0.78:
        return "subtractive (square/pulse oscillator)", 0.7
    if saw_fit > 0.82 and monotonic > 0.6:
        return "subtractive (saw oscillator)", 0.75
    if high_energy > 0.25 and monotonic < 0.5:
        return "wavetable", 0.5
    if flatness > 0.3:
        return "sample / acoustic source", 0.45
    return "subtractive", 0.35


def estimate_filter(y: np.ndarray, sr: int, note_starts: np.ndarray) -> tuple[str, float, float, bool]:
    """Return ``(type, cutoff_hz, resonance, has_envelope)``.

    A moving cutoff is detected by comparing the spectral centroid early in
    each note against later in the same note — a filter envelope is one of the
    most audible and most imitable parts of a patch.
    """
    import librosa

    if y.size < 4096:
        return "lowpass", 20000.0, 0.0, False

    spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=256))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    average = spec.mean(axis=1)
    total = max(average.sum(), 1e-9)
    cumulative = np.cumsum(average) / total

    cutoff = float(freqs[min(int(np.searchsorted(cumulative, 0.92)), freqs.size - 1)])

    # Resonance: a peak just below the roll-off point.
    index = int(np.searchsorted(freqs, cutoff))
    resonance = 0.0
    if 8 < index < average.size - 4:
        neighbourhood = average[max(0, index - 12) : index + 4]
        if neighbourhood.size > 4:
            local_peak = float(neighbourhood.max())
            baseline = float(np.median(average[max(0, index - 40) : index]))
            resonance = float(np.clip((local_peak / max(baseline, 1e-9) - 1.0) / 6.0, 0.0, 1.0))

    # Filter envelope: does brightness change within a note?
    has_envelope = False
    if note_starts.size >= 6:
        frame_rate = sr / 256
        early, late = [], []
        for t in note_starts[:80]:
            index = int(t * frame_rate)
            if index + 24 >= spec.shape[1]:
                continue
            window = spec[:, index : index + 24]
            centroid = (freqs[:, None] * window).sum(axis=0) / np.maximum(window.sum(axis=0), 1e-9)
            if centroid.size >= 12:
                early.append(float(centroid[:6].mean()))
                late.append(float(centroid[-6:].mean()))
        if len(early) >= 4:
            ratio = float(np.mean(late)) / max(float(np.mean(early)), 1e-9)
            has_envelope = ratio < 0.72 or ratio > 1.38

    low_share = float(average[freqs < 500].sum() / total)
    filter_type = "lowpass" if low_share > 0.3 else "bandpass" if low_share > 0.08 else "highpass"
    return filter_type, cutoff, resonance, has_envelope


def estimate_unison(y: np.ndarray, sr: int, fundamental: float) -> tuple[int, float]:
    """Estimate voice count and detune from the width of the fundamental peak.

    A single oscillator gives a needle-thin peak; unison voices detuned
    against each other broaden it, and the broadening is roughly proportional
    to the detune amount.
    """
    if fundamental <= 0 or y.size < 8192:
        return 1, 0.0
    n_fft = 32768
    take = min(y.size, n_fft)
    windowed = y[:take] * np.hanning(take)
    spectrum = np.abs(np.fft.rfft(windowed, n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    index = int(np.argmin(np.abs(freqs - fundamental)))
    span = int(fundamental * 0.06 / (freqs[1] - freqs[0])) + 4
    lo, hi = max(0, index - span), min(spectrum.size, index + span)
    region = spectrum[lo:hi]
    if region.size < 8 or region.max() < 1e-12:
        return 1, 0.0

    half_power = region.max() * 0.5
    above = np.nonzero(region >= half_power)[0]
    if above.size < 2:
        return 1, 0.0
    width_hz = float((above[-1] - above[0]) * (freqs[1] - freqs[0]))
    cents = float(1200.0 * np.log2(1.0 + width_hz / max(fundamental, 1e-9)))

    peaks, _ = scipy_signal.find_peaks(region, height=region.max() * 0.25)
    voices = int(np.clip(peaks.size, 1, 9))
    if cents < 4.0:
        return 1, 0.0
    return max(voices, 2 if cents > 8 else 1), float(np.clip(cents, 0.0, 100.0))


# ---------------------------------------------------------------------------
# Recipe
# ---------------------------------------------------------------------------


def write_recipe(guess: SoundDesignGuess, role: str) -> str:
    """Turn the parameter estimates into instructions a producer can follow."""
    lines: list[str] = []
    method = guess.synthesis_type

    if "saw" in method:
        lines.append("1. Start with a single saw oscillator.")
    elif "square" in method or "pulse" in method:
        lines.append("1. Start with a square/pulse oscillator (try ~35-50% pulse width).")
    elif method == "fm":
        lines.append(
            "1. Use two FM operators. Set the modulator ratio to 1:1 or 2:1 and raise the "
            "index until the brightness matches."
        )
    elif method == "wavetable":
        lines.append("1. Load a basic wavetable and park the position on a bright frame.")
    elif "sample" in method:
        lines.append("1. This reads as a sample rather than a synth — start from a one-shot.")
    else:
        lines.append("1. Start with a saw or square oscillator.")

    if guess.unison_voices > 1:
        lines.append(
            f"2. Set unison to {guess.unison_voices} voices with about "
            f"{guess.detune_cents:.0f} cents of detune."
        )
    else:
        lines.append("2. Keep it to one voice — the peak is narrow, so no unison.")

    lines.append(
        f"3. Filter: {guess.filter_type} at roughly {guess.filter_cutoff_hz:.0f} Hz"
        + (f", resonance around {guess.filter_resonance:.2f}" if guess.filter_resonance > 0.05
           else ", no obvious resonance")
        + "."
    )
    if guess.filter_envelope:
        lines.append(
            "4. The cutoff moves over each note — route an envelope to it. That movement is a "
            "big part of the character."
        )
    else:
        lines.append("4. Cutoff is static; no filter envelope needed.")

    lines.append(
        f"5. Amp envelope: attack {guess.attack * 1000:.0f} ms, decay "
        f"{guess.decay * 1000:.0f} ms, sustain {guess.sustain:.2f}, release "
        f"{guess.release * 1000:.0f} ms."
    )

    hints = {
        "bassline": "Keep it mono below ~120 Hz and sidechain it to the kick.",
        "pad": "Widen with unison or chorus and sit it behind the lead.",
        "lead": "A touch of delay in time with the tempo will place it in the mix.",
        "arpeggio": "Set the arpeggiator to 1/16 and match the note length above.",
        "stab": "Very short decay, and reverb with the tail cut by the sidechain.",
        "chords": "Voice it around the middle octave and leave room for the bass.",
    }
    if role in hints:
        lines.append(f"6. {hints[role]}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def analyze_sound_design(
    y: np.ndarray,
    sr: int,
    *,
    stem_name: str = "stem",
    notes: list[Note] | None = None,
    role: str = "unknown",
) -> SoundDesignGuess | None:
    """Reconstruct a plausible patch for one layer."""
    if y.size < sr // 2 or float(np.max(np.abs(y))) < 1e-5:
        return None

    guess = SoundDesignGuess(stem=stem_name)

    note_starts = np.array([n.start for n in notes]) if notes else np.array([])
    fundamental = 0.0
    if notes:
        from retrack.audio.dsp import midi_to_hz

        pitches = [n.pitch for n in notes]
        fundamental = float(midi_to_hz(float(np.median(pitches))))
    else:
        # No transcription available: take the strongest low-frequency peak.
        n_fft = 16384
        take = min(y.size, n_fft * 2)
        freqs, psd = scipy_signal.welch(y[:take], sr, nperseg=min(n_fft, take))
        band = (freqs > 40) & (freqs < 2000)
        if band.any():
            fundamental = float(freqs[band][np.argmax(psd[band])])

    guess.attack, guess.decay, guess.sustain, guess.release = estimate_adsr(
        y, sr, note_starts if note_starts.size else np.array([0.0])
    )

    profile = harmonic_profile(y, sr, fundamental)
    guess.oscillators = [
        {"harmonic": i + 1, "level": round(float(v), 4)}
        for i, v in enumerate(profile)
        if v > 0.02
    ]

    import librosa

    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))

    # Inharmonicity: how much energy sits away from the harmonic series.
    inharmonicity = 0.0
    if fundamental > 0:
        n_fft = 8192
        take = min(y.size, n_fft * 2)
        freqs, psd = scipy_signal.welch(y[:take], sr, nperseg=min(n_fft, take))
        harmonic_mask = np.zeros_like(freqs, dtype=bool)
        for h in range(1, 16):
            target = fundamental * h
            if target >= sr / 2:
                break
            harmonic_mask |= np.abs(freqs - target) < max(fundamental * 0.04, 8.0)
        total = float(psd.sum())
        if total > 1e-20:
            inharmonicity = float(1.0 - psd[harmonic_mask].sum() / total)

    guess.synthesis_type, guess.confidence = classify_synthesis(
        profile, flatness, inharmonicity
    )

    (
        guess.filter_type,
        guess.filter_cutoff_hz,
        guess.filter_resonance,
        guess.filter_envelope,
    ) = estimate_filter(y, sr, note_starts)

    guess.unison_voices, guess.detune_cents = estimate_unison(y, sr, fundamental)

    # Cap confidence: many patches are spectrally indistinguishable, and
    # over-stating this would be the most misleading thing the program could do.
    guess.confidence = float(np.clip(guess.confidence, 0.1, 0.65))
    guess.recipe = write_recipe(guess, role)

    log.info(
        "sound design '%s': %s, filter %s @ %.0f Hz%s, %d voices, A%.0fms D%.0fms S%.2f R%.0fms",
        stem_name, guess.synthesis_type, guess.filter_type, guess.filter_cutoff_hz,
        " (moving)" if guess.filter_envelope else "", guess.unison_voices,
        guess.attack * 1000, guess.decay * 1000, guess.sustain, guess.release * 1000,
    )
    return guess
