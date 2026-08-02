"""Stem separation.

Two backends:

* **Demucs / HTDemucs** (MIT, open weights) when torch is available. This is
  the state of the art in open-source separation — roughly 9 dB SDR on vocals
  — and is what you want if the machine can run it.
* **RETRACK's built-in spectral separator** otherwise. Median-filter harmonic /
  percussive separation followed by multiband masking and a tonal/transient
  split. It is genuinely worse (~4-5 dB) and the module says so, but it needs
  no GPU, no download and no torch, and for the purpose this program puts
  stems to — measuring per-layer energy, activity regions and effect chains —
  it is entirely serviceable.

The point of separating here is *not* to produce release-quality stems. It is
to let every downstream analysis look at one layer at a time: transcribe the
bass without the drums on top of it, detect the drum pattern without the pad
smearing the onsets, measure the sidechain by comparing the bass envelope to
the kick.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from retrack.analysis.features import StemInfo
from retrack.audio.io import AudioBuffer, save_audio
from retrack.logging_setup import get_logger
from retrack.system import deps

log = get_logger(__name__)

#: The canonical stem names RETRACK works with everywhere.
STEM_NAMES_4 = ("drums", "bass", "other", "vocals")
STEM_NAMES_6 = ("drums", "bass", "other", "vocals", "piano", "guitar")


# ---------------------------------------------------------------------------
# Demucs
# ---------------------------------------------------------------------------


def separate_demucs(
    buffer: AudioBuffer,
    *,
    model: str = "htdemucs",
    device: str = "cpu",
    shifts: int = 1,
    segment: int | None = None,
    progress: bool = False,
) -> dict[str, np.ndarray]:
    """Run Demucs. Returns ``{stem_name: (channels, frames)}``."""
    deps.require("demucs")
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    started = time.time()
    net = get_model(model)
    net.eval()
    net.to(device)

    # Demucs expects its own sample rate and always stereo.
    target_sr = int(getattr(net, "samplerate", 44100))
    source = buffer.resampled(target_sr) if buffer.sr != target_sr else buffer
    audio = torch.from_numpy(source.stereo()).unsqueeze(0).to(device)

    # Demucs normalises internally by the mixture statistics; replicating that
    # here keeps the output scale consistent with the reference implementation.
    reference = audio.mean(dim=1)
    mean, std = reference.mean(), reference.std()
    audio = (audio - mean) / max(float(std), 1e-8)

    kwargs: dict = {"shifts": shifts, "split": True, "overlap": 0.25, "progress": progress}
    if segment:
        kwargs["segment"] = segment

    with torch.no_grad():
        estimates = apply_model(net, audio, device=device, **kwargs)[0]
    estimates = estimates * std + mean

    stems: dict[str, np.ndarray] = {}
    for name, tensor in zip(net.sources, estimates, strict=False):
        data = tensor.cpu().numpy().astype(np.float32)
        if target_sr != buffer.sr:
            data = AudioBuffer(data, target_sr).resampled(buffer.sr).samples
        # Length can drift by a frame after resampling; pin it to the source.
        if data.shape[1] != buffer.frames:
            if data.shape[1] > buffer.frames:
                data = data[:, : buffer.frames]
            else:
                data = np.pad(data, ((0, 0), (0, buffer.frames - data.shape[1])))
        stems[str(name)] = data

    log.info(
        "demucs '%s' on %s: %d stems in %.1f s (%.2fx realtime)",
        model, device, len(stems), time.time() - started,
        buffer.duration / max(time.time() - started, 1e-6),
    )
    return stems


# ---------------------------------------------------------------------------
# Built-in spectral separator
# ---------------------------------------------------------------------------


def _soft_mask(target: np.ndarray, total: np.ndarray, power: float = 2.0) -> np.ndarray:
    """Wiener-style soft mask. Softer than a binary mask, far fewer artefacts."""
    numerator = np.abs(target) ** power
    denominator = numerator + np.abs(total - target) ** power + 1e-9
    return numerator / denominator


def separate_spectral(buffer: AudioBuffer) -> dict[str, np.ndarray]:
    """Classical four-way split with no neural network.

    The chain is: HPSS to split transient from tonal content, then frequency
    masking to pull the bass out of the tonal part and to route low-frequency
    transients (the kick) to drums, then a mid/side trick for vocals, which in
    almost all produced music sit dead centre.
    """
    import librosa

    started = time.time()
    sr = buffer.sr
    stereo = buffer.stereo()
    n_fft, hop = 2048, 512
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    spec_l = librosa.stft(stereo[0], n_fft=n_fft, hop_length=hop)
    spec_r = librosa.stft(stereo[1], n_fft=n_fft, hop_length=hop)
    mag_l, mag_r = np.abs(spec_l), np.abs(spec_r)
    magnitude = (mag_l + mag_r) * 0.5

    # margin=1.0 keeps the decomposition *complete*: harmonic + percussive
    # sums back to the input. A larger margin makes each side more selective,
    # but the energy it rejects belongs to neither output and is simply lost —
    # which silently deletes exactly the ambiguous mid-band material (pads,
    # plucked stabs, arps) that the "other" stem is supposed to contain.
    h_mag, p_mag = librosa.decompose.hpss(magnitude, margin=1.0)

    very_low = freqs < 120.0
    low = freqs < 200.0
    mid_high = (freqs >= 200.0) & (freqs < 8000.0)
    high = freqs >= 8000.0

    # --- drums: percussive content everywhere, plus the kick's tonal body ----
    drums_mag = p_mag.copy()
    drums_mag[very_low] += h_mag[very_low] * 0.60

    # --- bass: sustained low-frequency harmonic content ----------------------
    bass_mag = np.zeros_like(magnitude)
    bass_mag[low] = h_mag[low]
    bass_mag[very_low] *= 0.55  # the kick already claimed part of this band

    # --- other: sustained mid/high harmonic content --------------------------
    other_mag = np.zeros_like(magnitude)
    other_mag[mid_high] = h_mag[mid_high]
    other_mag[high] = h_mag[high] * 0.7

    # --- vocals: centre-panned, mid-band, harmonic ---------------------------
    # A bin is "centred" when both channels carry it at a similar level.
    balance = np.abs(mag_l - mag_r) / (mag_l + mag_r + 1e-9)
    centred = np.clip(1.0 - balance / 0.35, 0.0, 1.0)
    vocal_band = (freqs >= 180.0) & (freqs < 6000.0)
    vocal_mag = np.zeros_like(magnitude)
    vocal_mag[vocal_band] = h_mag[vocal_band] * centred[vocal_band]

    # "other" keeps whatever the vocal mask did not claim.
    other_mag = np.maximum(other_mag - vocal_mag, 0.0)

    targets = {
        "drums": drums_mag,
        "bass": bass_mag,
        "other": other_mag,
        "vocals": vocal_mag,
    }

    # Normalise the masks so they partition the mixture instead of each being
    # computed independently against it. Without this the stems do not sum
    # back to the input and the energy-share figures are meaningless.
    total = sum(np.square(t) for t in targets.values()) + 1e-9

    stems: dict[str, np.ndarray] = {}
    for name, target in targets.items():
        mask = np.square(target) / total
        left = librosa.istft(spec_l * mask, hop_length=hop, length=buffer.frames)
        right = librosa.istft(spec_r * mask, hop_length=hop, length=buffer.frames)
        stems[name] = np.nan_to_num(
            np.stack([left, right]), nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)

    log.info(
        "built-in spectral separation: 4 stems in %.1f s. Quality is well below "
        "Demucs (~4-5 dB vs ~9 dB SDR); install the [ai] extra to upgrade.",
        time.time() - started,
    )
    return stems


# ---------------------------------------------------------------------------
# Stem statistics
# ---------------------------------------------------------------------------


def active_regions(
    data: np.ndarray, sr: int, *, threshold_db: float = -42.0, min_duration: float = 0.4
) -> list[tuple[float, float]]:
    """Time ranges where a stem is actually audible.

    Used by the arrangement view to draw clip blocks, and by the structure
    labeller to say "the bass drops out here".
    """
    mono = data.mean(axis=0) if data.ndim == 2 else data
    if mono.size == 0:
        return []

    frame, hop = 2048, 512
    n_frames = max(1, (mono.size - frame) // hop + 1)
    starts = np.arange(n_frames) * hop
    power = np.concatenate([[0.0], np.cumsum(mono.astype(np.float64) ** 2)])
    rms = np.sqrt((power[np.minimum(starts + frame, mono.size)] - power[starts]) / frame)

    db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    peak = db.max()
    if not np.isfinite(peak):
        return []
    # Threshold relative to this stem's own peak, so a quiet stem is not
    # declared silent just because the mix is loud.
    active = db > max(threshold_db, peak - 40.0)

    regions: list[tuple[float, float]] = []
    start_index: int | None = None
    for i, flag in enumerate(active):
        if flag and start_index is None:
            start_index = i
        elif not flag and start_index is not None:
            a, b = start_index * hop / sr, i * hop / sr
            if b - a >= min_duration:
                regions.append((a, b))
            start_index = None
    if start_index is not None:
        a, b = start_index * hop / sr, mono.size / sr
        if b - a >= min_duration:
            regions.append((a, b))

    # Bridge gaps shorter than a bar-ish, so a stem that pulses with the
    # sidechain does not fragment into hundreds of regions.
    merged: list[tuple[float, float]] = []
    for region in regions:
        if merged and region[0] - merged[-1][1] < 0.75:
            merged[-1] = (merged[-1][0], region[1])
        else:
            merged.append(region)
    return merged


def describe_stem(name: str, data: np.ndarray, sr: int, *, method: str = "") -> StemInfo:
    """Measure everything the rest of the program wants to know about a stem."""
    from retrack.audio.loudness import measure_loudness

    info = StemInfo(name=name, method=method)
    if data.size == 0 or np.max(np.abs(data)) < 1e-9:
        return info

    info.peak_dbfs = float(20.0 * np.log10(max(np.max(np.abs(data)), 1e-12)))
    try:
        info.loudness_lufs = measure_loudness(data, sr).integrated_lufs
    except Exception:
        info.loudness_lufs = info.peak_dbfs

    info.active_regions = active_regions(data, sr)

    mono = data.mean(axis=0) if data.ndim == 2 else data
    spectrum = np.abs(np.fft.rfft(mono[: min(mono.size, sr * 30)]))
    freqs = np.fft.rfftfreq(min(mono.size, sr * 30), 1.0 / sr)
    total = spectrum.sum()
    if total > 1e-9:
        cumulative = np.cumsum(spectrum) / total
        info.freq_low = float(freqs[np.searchsorted(cumulative, 0.05)])
        info.freq_high = float(freqs[min(np.searchsorted(cumulative, 0.95), freqs.size - 1)])

    if data.ndim == 2 and data.shape[0] == 2:
        mid = (data[0] + data[1]) * 0.5
        side = (data[0] - data[1]) * 0.5
        mid_rms = float(np.sqrt(np.mean(mid**2)))
        side_rms = float(np.sqrt(np.mean(side**2)))
        info.stereo_width = float(side_rms / max(mid_rms + side_rms, 1e-9))

    return info


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def separate(
    buffer: AudioBuffer,
    *,
    backend: str = "auto",
    model: str = "htdemucs",
    device: str = "cpu",
    stem_count: int = 4,
    shifts: int = 1,
    segment: int | None = None,
    output_dir: Path | None = None,
    write_files: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, StemInfo], str]:
    """Separate *buffer* into stems.

    Returns ``(audio_by_stem, info_by_stem, backend_used)``.
    """
    if backend == "none":
        return {}, {}, "none"

    use_demucs = backend in ("auto", "demucs") and deps.has("demucs") and deps.has("torch")
    if backend == "demucs" and not use_demucs:
        log.warning(
            "demucs requested but not installed; using the built-in spectral separator "
            "(install with: pip install -e \".[ai]\")"
        )

    if use_demucs:
        chosen = model
        if stem_count == 6 and "6s" not in model:
            chosen = "htdemucs_6s"
        try:
            stems = separate_demucs(
                buffer, model=chosen, device=device, shifts=shifts, segment=segment
            )
            used = f"demucs:{chosen}"
        except Exception as exc:
            log.warning("demucs failed (%s); falling back to the spectral separator", exc)
            stems = separate_spectral(buffer)
            used = "spectral(fallback)"
    else:
        stems = separate_spectral(buffer)
        used = "spectral"

    info: dict[str, StemInfo] = {}
    for name, data in stems.items():
        info[name] = describe_stem(name, data, buffer.sr, method=used)

    # Share is computed from *loudness*, not raw energy. Raw sum-of-squares is
    # dominated by the sub-bass — a kick at 50 Hz carries a hundred times the
    # energy of a pad at 1 kHz at the same perceived level — so an energy split
    # reports "drums 72%, everything else 0.3%" for a mix where the pad is
    # clearly audible. K-weighted loudness is what the listener hears, and is
    # what makes this number mean anything in the UI.
    weights = {
        name: 10.0 ** (stem.loudness_lufs / 10.0)
        if np.isfinite(stem.loudness_lufs)
        else 0.0
        for name, stem in info.items()
    }
    total_weight = sum(weights.values()) or 1.0
    for name, stem in info.items():
        stem.energy_share = float(weights[name] / total_weight)

    for name, data in stems.items():
        stem_info = info[name]
        if write_files and output_dir is not None:
            path = Path(output_dir) / f"{name}.wav"
            try:
                save_audio(AudioBuffer(data, buffer.sr), path)
                stem_info.path = str(path)
            except Exception as exc:
                log.warning("could not write stem %s: %s", name, exc)
        info[name] = stem_info

    log.info(
        "stems (%s): %s",
        used,
        ", ".join(f"{n} {i.energy_share:.0%}" for n, i in info.items()),
    )
    return stems, info, used
