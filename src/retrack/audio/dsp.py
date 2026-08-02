"""Shared DSP building blocks.

Everything here is pure NumPy/SciPy with no librosa dependency, so it can be
used inside the realtime audio callback where librosa's lazy imports and numba
JIT would be unacceptable. Analysis-only helpers that *may* use librosa live in
``retrack.analysis``.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

# ---------------------------------------------------------------------------
# Level conversions
# ---------------------------------------------------------------------------

_EPS = 1e-12


def db_to_lin(db: float | np.ndarray) -> float | np.ndarray:
    return 10.0 ** (np.asarray(db, dtype=np.float64) / 20.0)


def lin_to_db(lin: float | np.ndarray, floor_db: float = -120.0) -> float | np.ndarray:
    value = 20.0 * np.log10(np.maximum(np.abs(np.asarray(lin, dtype=np.float64)), _EPS))
    return np.maximum(value, floor_db)


def power_to_db(power: np.ndarray, floor_db: float = -120.0) -> np.ndarray:
    return np.maximum(10.0 * np.log10(np.maximum(power, _EPS)), floor_db)


# ---------------------------------------------------------------------------
# Musical conversions
# ---------------------------------------------------------------------------

#: MIDI note 69 = A4 = 440 Hz.
A4_MIDI = 69
NOTE_NAMES_SHARP = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
NOTE_NAMES_FLAT = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")


def hz_to_midi(hz: float | np.ndarray, a4: float = 440.0) -> float | np.ndarray:
    hz = np.asarray(hz, dtype=np.float64)
    return np.where(hz > 0, A4_MIDI + 12.0 * np.log2(np.maximum(hz, _EPS) / a4), 0.0)


def midi_to_hz(midi: float | np.ndarray, a4: float = 440.0) -> float | np.ndarray:
    return a4 * 2.0 ** ((np.asarray(midi, dtype=np.float64) - A4_MIDI) / 12.0)


def midi_to_name(midi: int, *, flats: bool = False) -> str:
    names = NOTE_NAMES_FLAT if flats else NOTE_NAMES_SHARP
    return f"{names[int(midi) % 12]}{int(midi) // 12 - 1}"


def beats_to_seconds(beats: float, bpm: float) -> float:
    return beats * 60.0 / bpm if bpm > 0 else 0.0


def seconds_to_beats(seconds: float, bpm: float) -> float:
    return seconds * bpm / 60.0 if bpm > 0 else 0.0


# ---------------------------------------------------------------------------
# Windows and framing
# ---------------------------------------------------------------------------


def frame_signal(x: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """Zero-copy framing via stride tricks. Returns ``(n_frames, frame_length)``."""
    x = np.ascontiguousarray(x)
    if x.shape[-1] < frame_length:
        x = np.pad(x, (0, frame_length - x.shape[-1]))
    n_frames = 1 + (x.shape[-1] - frame_length) // hop_length
    strides = (x.strides[-1] * hop_length, x.strides[-1])
    return np.lib.stride_tricks.as_strided(x, (n_frames, frame_length), strides, writeable=False)


def stft(
    x: np.ndarray,
    n_fft: int = 2048,
    hop_length: int = 512,
    window: str = "hann",
    center: bool = True,
    pad_mode: str = "constant",
) -> np.ndarray:
    """Short-time Fourier transform. Returns ``(n_freq, n_frames)`` complex64.

    ``pad_mode`` defaults to ``"constant"`` to match librosa >= 0.10, so
    spectra produced here and by librosa are interchangeable.
    """
    if center:
        x = np.pad(x, n_fft // 2, mode=pad_mode)  # type: ignore[arg-type]
    win = signal.get_window(window, n_fft, fftbins=True).astype(np.float32)
    frames = frame_signal(x.astype(np.float32), n_fft, hop_length)
    return np.fft.rfft(frames * win, axis=1).astype(np.complex64).T


def istft(
    spec: np.ndarray,
    hop_length: int = 512,
    window: str = "hann",
    center: bool = True,
    length: int | None = None,
) -> np.ndarray:
    """Inverse STFT with proper window-sum normalisation (COLA compliant)."""
    n_fft = 2 * (spec.shape[0] - 1)
    win = signal.get_window(window, n_fft, fftbins=True).astype(np.float32)
    frames = np.fft.irfft(spec.T, n=n_fft, axis=1).astype(np.float32)

    n_frames = frames.shape[0]
    out_len = n_fft + hop_length * (n_frames - 1)
    out = np.zeros(out_len, dtype=np.float32)
    win_sum = np.zeros(out_len, dtype=np.float32)

    win_sq = win**2
    for i in range(n_frames):
        start = i * hop_length
        out[start : start + n_fft] += frames[i] * win
        win_sum[start : start + n_fft] += win_sq

    out /= np.maximum(win_sum, 1e-8)

    if center and out_len > n_fft:
        # Drop the leading pad. The trailing pad is only dropped when the
        # caller did not tell us the true length — trimming it unconditionally
        # would throw away up to `hop_length` samples of real signal, because
        # the frame count rounds down.
        out = out[n_fft // 2 :]
        if length is None:
            out = out[: max(0, out.size - n_fft // 2)]
    if length is not None:
        out = out[:length] if out.size >= length else np.pad(out, (0, length - out.size))
    return out


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def butter_filter(
    x: np.ndarray,
    sr: int,
    cutoff: float | tuple[float, float],
    btype: str = "low",
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth. ``filtfilt`` doubles the effective order."""
    nyq = sr * 0.5
    if isinstance(cutoff, tuple):
        wn = (max(cutoff[0], 1.0) / nyq, min(cutoff[1], nyq - 1.0) / nyq)
    else:
        wn = min(max(cutoff, 1.0), nyq - 1.0) / nyq
    sos = signal.butter(order, wn, btype=btype, output="sos")
    axis = -1
    return signal.sosfiltfilt(sos, x, axis=axis).astype(np.float32)


def biquad_coeffs(
    kind: str, sr: int, freq: float, q: float = 0.707, gain_db: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """RBJ audio-EQ-cookbook biquad coefficients.

    Used by the live mixer's 3-band EQ where we need a *realtime* filter that
    can be swept without artefacts.
    """
    freq = float(np.clip(freq, 10.0, sr * 0.49))
    a_gain = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / sr
    cos_w0, sin_w0 = np.cos(w0), np.sin(w0)
    alpha = sin_w0 / (2.0 * max(q, 1e-3))

    if kind == "lowpass":
        b = np.array([(1 - cos_w0) / 2, 1 - cos_w0, (1 - cos_w0) / 2])
        a = np.array([1 + alpha, -2 * cos_w0, 1 - alpha])
    elif kind == "highpass":
        b = np.array([(1 + cos_w0) / 2, -(1 + cos_w0), (1 + cos_w0) / 2])
        a = np.array([1 + alpha, -2 * cos_w0, 1 - alpha])
    elif kind == "bandpass":
        b = np.array([alpha, 0.0, -alpha])
        a = np.array([1 + alpha, -2 * cos_w0, 1 - alpha])
    elif kind == "notch":
        b = np.array([1.0, -2 * cos_w0, 1.0])
        a = np.array([1 + alpha, -2 * cos_w0, 1 - alpha])
    elif kind == "peaking":
        b = np.array([1 + alpha * a_gain, -2 * cos_w0, 1 - alpha * a_gain])
        a = np.array([1 + alpha / a_gain, -2 * cos_w0, 1 - alpha / a_gain])
    elif kind == "lowshelf":
        sq = 2.0 * np.sqrt(a_gain) * alpha
        b = np.array([
            a_gain * ((a_gain + 1) - (a_gain - 1) * cos_w0 + sq),
            2 * a_gain * ((a_gain - 1) - (a_gain + 1) * cos_w0),
            a_gain * ((a_gain + 1) - (a_gain - 1) * cos_w0 - sq),
        ])
        a = np.array([
            (a_gain + 1) + (a_gain - 1) * cos_w0 + sq,
            -2 * ((a_gain - 1) + (a_gain + 1) * cos_w0),
            (a_gain + 1) + (a_gain - 1) * cos_w0 - sq,
        ])
    elif kind == "highshelf":
        sq = 2.0 * np.sqrt(a_gain) * alpha
        b = np.array([
            a_gain * ((a_gain + 1) + (a_gain - 1) * cos_w0 + sq),
            -2 * a_gain * ((a_gain - 1) + (a_gain + 1) * cos_w0),
            a_gain * ((a_gain + 1) + (a_gain - 1) * cos_w0 - sq),
        ])
        a = np.array([
            (a_gain + 1) - (a_gain - 1) * cos_w0 + sq,
            2 * ((a_gain - 1) - (a_gain + 1) * cos_w0),
            (a_gain + 1) - (a_gain - 1) * cos_w0 - sq,
        ])
    else:
        raise ValueError(f"unknown biquad kind: {kind}")

    return (b / a[0]).astype(np.float64), (a / a[0]).astype(np.float64)


class BiquadState:
    """Stateful Direct-Form-II-transposed biquad for streaming audio.

    Keeping the state between callbacks is what prevents clicks when a knob is
    turned mid-buffer.
    """

    __slots__ = ("a", "b", "z")

    def __init__(self, b: np.ndarray, a: np.ndarray, channels: int = 2) -> None:
        self.b = b
        self.a = a
        self.z = np.zeros((channels, 2), dtype=np.float64)

    def set_coeffs(self, b: np.ndarray, a: np.ndarray) -> None:
        self.b, self.a = b, a

    def process(self, x: np.ndarray) -> np.ndarray:
        """*x* is ``(channels, frames)``."""
        out = np.empty_like(x, dtype=np.float32)
        for ch in range(x.shape[0]):
            y, self.z[ch] = signal.lfilter(self.b, self.a, x[ch], zi=self.z[ch])
            out[ch] = y
        return out

    def reset(self) -> None:
        self.z[:] = 0.0


# ---------------------------------------------------------------------------
# Envelopes and dynamics
# ---------------------------------------------------------------------------


def envelope_follower(
    x: np.ndarray, sr: int, attack_ms: float = 5.0, release_ms: float = 100.0
) -> np.ndarray:
    """Classic one-pole attack/release detector on the rectified signal."""
    rectified = np.abs(x)
    a_coef = float(np.exp(-1.0 / (sr * attack_ms / 1000.0)))
    r_coef = float(np.exp(-1.0 / (sr * release_ms / 1000.0)))

    env = np.empty_like(rectified)
    prev = 0.0
    for i, sample in enumerate(rectified):
        coef = a_coef if sample > prev else r_coef
        prev = coef * prev + (1.0 - coef) * sample
        env[i] = prev
    return env


def rms_envelope(x: np.ndarray, frame_length: int = 2048, hop_length: int = 512) -> np.ndarray:
    """Frame-wise RMS. Much faster than :func:`envelope_follower` for analysis."""
    frames = frame_signal(x, frame_length, hop_length)
    return np.sqrt(np.mean(np.square(frames.astype(np.float64)), axis=1)).astype(np.float32)


def crest_factor(x: np.ndarray) -> float:
    """Peak-to-RMS ratio in dB. A blunt but effective compression indicator."""
    rms = float(np.sqrt(np.mean(np.square(x))))
    peak = float(np.max(np.abs(x)))
    if rms <= _EPS:
        return 0.0
    return float(20.0 * np.log10(peak / rms))


def soft_clip(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    """tanh saturation — the limiter of last resort in the live engine."""
    return np.tanh(x * drive).astype(np.float32) / np.tanh(drive)


# ---------------------------------------------------------------------------
# Spectral helpers
# ---------------------------------------------------------------------------


def spectral_centroid(magnitude: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Brightness, in Hz, per frame."""
    total = np.maximum(magnitude.sum(axis=0), _EPS)
    return (freqs[:, None] * magnitude).sum(axis=0) / total


def spectral_flatness(magnitude: np.ndarray) -> np.ndarray:
    """Geometric/arithmetic mean ratio. Near 1 = noise, near 0 = tonal."""
    mag = np.maximum(magnitude, _EPS)
    geometric = np.exp(np.mean(np.log(mag), axis=0))
    arithmetic = np.mean(mag, axis=0)
    return (geometric / np.maximum(arithmetic, _EPS)).astype(np.float32)


def spectral_rolloff(magnitude: np.ndarray, freqs: np.ndarray, roll: float = 0.85) -> np.ndarray:
    """Frequency below which *roll* of the energy lies."""
    cumulative = np.cumsum(magnitude, axis=0)
    thresholds = cumulative[-1] * roll
    idx = np.argmax(cumulative >= thresholds[None, :], axis=0)
    return freqs[np.clip(idx, 0, len(freqs) - 1)]


def spectral_flux(magnitude: np.ndarray, *, rectify: bool = True) -> np.ndarray:
    """Frame-to-frame spectral change — the basis of onset detection."""
    diff = np.diff(magnitude, axis=1, prepend=magnitude[:, :1])
    if rectify:
        diff = np.maximum(diff, 0.0)
    return diff.sum(axis=0).astype(np.float32)


def band_energies(
    magnitude: np.ndarray, freqs: np.ndarray, bands: tuple[tuple[float, float], ...]
) -> np.ndarray:
    """Summed magnitude per frequency band. Returns ``(n_bands, n_frames)``."""
    out = np.zeros((len(bands), magnitude.shape[1]), dtype=np.float32)
    for i, (low, high) in enumerate(bands):
        mask = (freqs >= low) & (freqs < high)
        if mask.any():
            out[i] = magnitude[mask].sum(axis=0)
    return out


#: The band split RETRACK uses everywhere for mix analysis and drum detection.
#: Chosen to line up with how engineers actually talk about a mix.
STANDARD_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub", 20.0, 60.0),
    ("bass", 60.0, 150.0),
    ("low_mid", 150.0, 400.0),
    ("mid", 400.0, 1200.0),
    ("high_mid", 1200.0, 3500.0),
    ("presence", 3500.0, 8000.0),
    ("air", 8000.0, 20000.0),
)


# ---------------------------------------------------------------------------
# Normalisation and smoothing
# ---------------------------------------------------------------------------


def normalize(x: np.ndarray, target_peak: float = 0.99) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= _EPS:
        return x.astype(np.float32)
    return (x * (target_peak / peak)).astype(np.float32)


def smooth(x: np.ndarray, window: int = 5) -> np.ndarray:
    """Centred moving average that preserves length and endpoints."""
    if window <= 1 or x.size < window:
        return x
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(x.astype(np.float64), window // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: x.size].astype(np.float32)


def median_smooth(x: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1:
        return x
    if window % 2 == 0:
        window += 1
    return signal.medfilt(x.astype(np.float64), kernel_size=window).astype(np.float32)


def peak_pick(
    x: np.ndarray,
    *,
    pre_max: int = 3,
    post_max: int = 3,
    pre_avg: int = 10,
    post_avg: int = 10,
    delta: float = 0.05,
    wait: int = 3,
) -> np.ndarray:
    """Adaptive-threshold peak picker (Böck et al., DAFx-12).

    Returns indices. This is the same formulation librosa uses, reimplemented
    here so the realtime path does not need librosa.
    """
    if x.size == 0:
        return np.array([], dtype=int)

    peaks: list[int] = []
    last = -np.inf
    for i in range(x.size):
        lo_max, hi_max = max(0, i - pre_max), min(x.size, i + post_max + 1)
        if x[i] < x[lo_max:hi_max].max():
            continue
        lo_avg, hi_avg = max(0, i - pre_avg), min(x.size, i + post_avg + 1)
        if x[i] < x[lo_avg:hi_avg].mean() + delta:
            continue
        if i - last < wait:
            continue
        peaks.append(i)
        last = i
    return np.array(peaks, dtype=int)


def autocorrelate(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Normalised autocorrelation via FFT."""
    x = x - x.mean()
    n = int(2 ** np.ceil(np.log2(2 * x.size)))
    spec = np.fft.rfft(x, n)
    acf = np.fft.irfft(spec * np.conj(spec), n)[: x.size]
    if acf[0] > _EPS:
        acf = acf / acf[0]
    return acf[:max_lag] if max_lag else acf
