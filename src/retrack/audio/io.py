"""Audio loading and saving.

Three decode paths, tried in order:

1. **libsndfile** via ``soundfile`` — WAV/FLAC/OGG/AIFF/Opus. Fast, exact.
2. **FFmpeg subprocess** — everything else (MP3, M4A/AAC, WMA, and audio
   tracks inside video files). We pipe raw float32 out of ffmpeg rather than
   writing a temp file.
3. **audioread via librosa** — last resort if librosa's own backends work.

The module always returns an :class:`AudioBuffer` with a deterministic layout:
``samples`` is ``(channels, frames)`` float32, which is what every DSP stage in
RETRACK expects. Mono-vs-stereo confusion is the single most common source of
bugs in audio code, so the shape is asserted at the boundary.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from retrack.logging_setup import get_logger

log = get_logger(__name__)

#: Extensions libsndfile handles natively in the wheels we depend on.
_NATIVE_EXTS = {".wav", ".flac", ".ogg", ".oga", ".aiff", ".aif", ".aifc", ".opus", ".w64", ".caf"}

#: Everything here needs FFmpeg.
_FFMPEG_EXTS = {
    ".mp3", ".m4a", ".aac", ".wma", ".mp4", ".mkv", ".webm", ".mov", ".avi",
    ".m4v", ".wv", ".ape", ".mpc", ".tta", ".alac", ".amr", ".3gp",
}

SUPPORTED_EXTENSIONS = sorted(_NATIVE_EXTS | _FFMPEG_EXTS)


class AudioLoadError(RuntimeError):
    """Raised when no decode path could read the file."""


# ---------------------------------------------------------------------------
# Buffer
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AudioBuffer:
    """Immutable-by-convention audio container.

    Attributes
    ----------
    samples:
        ``(channels, frames)`` float32 in [-1, 1]. Always 2-D, even for mono.
    sr:
        Sample rate in Hz.
    path:
        Source file, when it came from disk.
    """

    samples: np.ndarray
    sr: int
    path: Path | None = None
    #: Populated by :func:`load_audio` from container/tag metadata.
    metadata: dict[str, str] = field(default_factory=dict)
    #: Peak sample value before any normalisation was applied on load.
    original_peak: float = 1.0

    def __post_init__(self) -> None:
        if self.samples.ndim == 1:
            self.samples = self.samples[np.newaxis, :]
        if self.samples.ndim != 2:
            raise ValueError(f"samples must be 1-D or 2-D, got shape {self.samples.shape}")
        # Guard against the classic (frames, channels) mix-up.
        if self.samples.shape[0] > self.samples.shape[1] and self.samples.shape[1] <= 8:
            log.debug("transposing suspicious buffer shape %s", self.samples.shape)
            self.samples = self.samples.T
        if self.samples.dtype != np.float32:
            self.samples = self.samples.astype(np.float32, copy=False)
        self.samples = np.ascontiguousarray(self.samples)

    # -- shape ---------------------------------------------------------------
    @property
    def channels(self) -> int:
        return int(self.samples.shape[0])

    @property
    def frames(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration(self) -> float:
        return self.frames / self.sr if self.sr else 0.0

    @property
    def is_mono(self) -> bool:
        return self.channels == 1

    def __len__(self) -> int:
        return self.frames

    # -- conversions ---------------------------------------------------------
    def mono(self) -> np.ndarray:
        """1-D mono mixdown. Uses mean, not sum, so headroom is preserved."""
        if self.channels == 1:
            return self.samples[0]
        return self.samples.mean(axis=0, dtype=np.float32)

    def stereo(self) -> np.ndarray:
        """``(2, frames)``. Mono is duplicated, >2 channels are downmixed."""
        if self.channels == 2:
            return self.samples
        if self.channels == 1:
            return np.repeat(self.samples, 2, axis=0)
        left = self.samples[0::2].mean(axis=0)
        right = self.samples[1::2].mean(axis=0)
        return np.stack([left, right]).astype(np.float32)

    def mid_side(self) -> tuple[np.ndarray, np.ndarray]:
        """Mid/side decomposition — the basis of the stereo-width analysis."""
        st = self.stereo()
        mid = (st[0] + st[1]) * 0.5
        side = (st[0] - st[1]) * 0.5
        return mid.astype(np.float32), side.astype(np.float32)

    def slice_seconds(self, start: float, end: float | None = None) -> AudioBuffer:
        a = max(0, int(round(start * self.sr)))
        b = self.frames if end is None else min(self.frames, int(round(end * self.sr)))
        return AudioBuffer(self.samples[:, a:b].copy(), self.sr, self.path, dict(self.metadata))

    def resampled(self, target_sr: int) -> AudioBuffer:
        if target_sr == self.sr:
            return self
        data = _resample(self.samples, self.sr, target_sr)
        return AudioBuffer(data, target_sr, self.path, dict(self.metadata))

    def with_samples(self, samples: np.ndarray) -> AudioBuffer:
        """Same header, new audio — used by every processing stage."""
        return AudioBuffer(samples, self.sr, self.path, dict(self.metadata))

    def peak(self) -> float:
        return float(np.max(np.abs(self.samples))) if self.frames else 0.0

    def rms(self) -> float:
        return float(np.sqrt(np.mean(np.square(self.samples)))) if self.frames else 0.0

    def describe(self) -> str:
        mm, ss = divmod(self.duration, 60)
        return (
            f"{int(mm)}:{ss:04.1f}  {self.sr} Hz  "
            f"{'mono' if self.is_mono else f'{self.channels}ch'}  peak {self.peak():.3f}"
        )


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------


def _resample(data: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Best available resampler, per channel.

    soxr (bundled with librosa >= 0.10) is both the fastest and the highest
    quality option; scipy's polyphase is the fallback; linear interpolation is
    the last resort and is only ever hit on a broken install.
    """
    if sr_in == sr_out:
        return data
    try:
        import soxr

        out = soxr.resample(data.T, sr_in, sr_out, quality="VHQ").T
        return np.ascontiguousarray(out.astype(np.float32))
    except Exception:
        pass
    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(int(sr_in), int(sr_out))
        up, down = sr_out // gcd, sr_in // gcd
        out = resample_poly(data, up, down, axis=1)
        return np.ascontiguousarray(out.astype(np.float32))
    except Exception:
        log.warning("falling back to linear resampling %d -> %d Hz", sr_in, sr_out)
        n_out = int(round(data.shape[1] * sr_out / sr_in))
        x_in = np.linspace(0.0, 1.0, data.shape[1], endpoint=False)
        x_out = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.stack([np.interp(x_out, x_in, ch) for ch in data]).astype(np.float32)


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def _load_soundfile(path: Path) -> tuple[np.ndarray, int, dict[str, str]]:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    meta: dict[str, str] = {}
    try:
        info = sf.SoundFile(str(path))
        meta["format"] = f"{info.format} / {info.subtype}"
        for key in ("title", "artist", "album", "date", "genre", "comment"):
            value = getattr(info, key, None)
            if value:
                meta[key] = str(value)
        info.close()
    except Exception:
        pass
    return data.T, int(sr), meta


def _ffprobe_metadata(path: Path) -> dict[str, str]:
    if not shutil.which("ffprobe"):
        return {}
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_format", "-show_streams", str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        raw = json.loads(proc.stdout or "{}")
    except Exception:
        return {}

    meta: dict[str, str] = {}
    fmt = raw.get("format", {})
    for key, value in (fmt.get("tags") or {}).items():
        meta[key.lower()] = str(value)
    if fmt.get("bit_rate"):
        meta["bitrate_kbps"] = str(int(int(fmt["bit_rate"]) / 1000))
    if fmt.get("format_long_name"):
        meta["container"] = str(fmt["format_long_name"])
    if fmt.get("duration"):
        meta["duration"] = str(fmt["duration"])
    for stream in raw.get("streams", []):
        if stream.get("codec_type") == "audio":
            meta["codec"] = str(stream.get("codec_long_name") or stream.get("codec_name") or "")
            if stream.get("sample_rate"):
                meta["source_sample_rate"] = str(stream["sample_rate"])
            if stream.get("channels"):
                meta["channels"] = str(stream["channels"])
            break
    return meta


def _load_ffmpeg(path: Path, sr: int | None) -> tuple[np.ndarray, int, dict[str, str]]:
    """Decode via FFmpeg into raw f32le on stdout.

    We ask FFmpeg for the native sample rate unless a target was requested,
    which avoids a double resample (ffmpeg's, then ours).
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioLoadError(
            f"'{path.name}' needs FFmpeg to decode, but ffmpeg is not on PATH.\n"
            "Install it with:  winget install Gyan.FFmpeg"
        )

    meta = _ffprobe_metadata(path)
    native_sr = int(meta.get("source_sample_rate") or 0) or None
    out_sr = sr or native_sr or 44100

    cmd = [
        ffmpeg, "-v", "error", "-nostdin",
        "-i", str(path),
        "-vn",                      # ignore any video stream
        "-map", "0:a:0",            # first audio stream only
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ar", str(out_sr),
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=900,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioLoadError(f"FFmpeg timed out decoding {path.name}") from exc

    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", "replace").strip()[:500]
        raise AudioLoadError(f"FFmpeg failed on {path.name}: {detail}")

    flat = np.frombuffer(proc.stdout, dtype="<f4")
    channels = 2
    if "channels" in meta:
        try:
            channels = max(1, int(meta["channels"]))
        except ValueError:
            channels = 2
    # FFmpeg preserved the source channel count; infer it from the byte count
    # when ffprobe did not tell us.
    if flat.size % channels != 0:
        channels = 1 if flat.size % 2 else 2
    data = flat.reshape(-1, channels).T
    return np.ascontiguousarray(data.astype(np.float32)), out_sr, meta


def _load_librosa(path: Path, sr: int | None) -> tuple[np.ndarray, int, dict[str, str]]:
    import librosa

    data, out_sr = librosa.load(str(path), sr=sr, mono=False)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    return data.astype(np.float32), int(out_sr), {}


def load_audio(
    path: str | Path,
    *,
    sr: int | None = None,
    mono: bool = False,
    max_duration: float | None = None,
    offset: float = 0.0,
    normalize: bool = False,
) -> AudioBuffer:
    """Load *path* into an :class:`AudioBuffer`.

    Parameters
    ----------
    sr:
        Target sample rate. ``None`` keeps the file's native rate.
    mono:
        Downmix on load. Prefer loading stereo and calling ``.mono()`` when you
        also need the stereo image — decoding twice is wasteful.
    max_duration:
        Truncate after this many seconds. Guards against a 3-hour DJ set being
        loaded into RAM by accident.
    normalize:
        Peak-normalise to 0.99. ``original_peak`` records what was there before.
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.is_dir():
        raise AudioLoadError(f"{path} is a directory, not an audio file")

    suffix = path.suffix.lower()
    errors: list[str] = []

    order: list[str]
    if suffix in _FFMPEG_EXTS:
        order = ["ffmpeg", "soundfile", "librosa"]
    else:
        order = ["soundfile", "ffmpeg", "librosa"]

    data = None
    src_sr = 0
    meta: dict[str, str] = {}
    for backend in order:
        try:
            if backend == "soundfile":
                data, src_sr, meta = _load_soundfile(path)
            elif backend == "ffmpeg":
                data, src_sr, meta = _load_ffmpeg(path, sr)
            else:
                data, src_sr, meta = _load_librosa(path, sr)
            log.debug("decoded %s via %s (%d Hz)", path.name, backend, src_sr)
            break
        except Exception as exc:
            errors.append(f"{backend}: {exc}")
            data = None

    if data is None:
        raise AudioLoadError(
            f"Could not decode {path.name}. Tried:\n  " + "\n  ".join(errors)
        )
    if data.size == 0:
        raise AudioLoadError(f"{path.name} decoded to zero samples (corrupt or empty file)")

    if offset > 0:
        start = int(offset * src_sr)
        data = data[:, start:]
    if max_duration is not None:
        limit = int(max_duration * src_sr)
        if data.shape[1] > limit:
            log.info("truncating %s to %.0f s", path.name, max_duration)
            data = data[:, :limit]

    original_peak = float(np.max(np.abs(data))) if data.size else 0.0

    if sr is not None and src_sr != sr:
        data = _resample(data, src_sr, sr)
        src_sr = sr
    if mono and data.shape[0] > 1:
        data = data.mean(axis=0, keepdims=True, dtype=np.float32)
    if normalize and original_peak > 0:
        data = (data / original_peak * 0.99).astype(np.float32)

    # Non-finite samples poison every downstream FFT.
    if not np.all(np.isfinite(data)):
        bad = int(np.count_nonzero(~np.isfinite(data)))
        log.warning("%s contained %d non-finite samples; zeroing them", path.name, bad)
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    buffer = AudioBuffer(data, src_sr, path, meta)
    buffer.original_peak = original_peak
    log.info("loaded %s — %s", path.name, buffer.describe())
    return buffer


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def save_audio(
    buffer: AudioBuffer | np.ndarray,
    path: str | Path,
    sr: int | None = None,
    *,
    subtype: str = "PCM_24",
    limit: bool = True,
) -> Path:
    """Write audio to *path*, creating parent directories.

    A hard clip guard is applied by default: writing samples above 1.0 to a
    PCM file wraps around and produces the worst sound in the world.
    """
    if isinstance(buffer, AudioBuffer):
        data, out_sr = buffer.samples, buffer.sr
    else:
        data = buffer if buffer.ndim == 2 else buffer[np.newaxis, :]
        out_sr = sr or 44100
    if sr is not None:
        out_sr = sr

    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)

    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if limit:
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        if peak > 0.999:
            log.debug("scaling output by %.3f to avoid clipping", 0.999 / peak)
            data = data * (0.999 / peak)

    try:
        import soundfile as sf

        sf.write(str(path), data.T, out_sr, subtype=subtype)
        return path
    except Exception as exc:
        log.warning("soundfile write failed (%s); using stdlib wave", exc)

    # Stdlib fallback: 16-bit PCM WAV.
    path = path.with_suffix(".wav")
    ints = np.clip(data.T * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(data.shape[0])
        wf.setsampwidth(2)
        wf.setframerate(out_sr)
        wf.writeframes(ints.tobytes())
    return path


# ---------------------------------------------------------------------------
# Cache keys
# ---------------------------------------------------------------------------


def audio_fingerprint_key(path: str | Path, *, blocks: int = 8, block_size: int = 262_144) -> str:
    """Stable content key for the analysis cache.

    Hashing a 60 MB WAV in full costs ~200 ms; hashing eight strided blocks
    plus the size costs ~2 ms and is more than specific enough to key a cache.
    The file size is folded in, so a truncated or extended file gets a new key.
    """
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(size).encode())
    digest.update(path.suffix.lower().encode())

    with path.open("rb") as fh:
        if size <= blocks * block_size:
            digest.update(fh.read())
        else:
            step = size // blocks
            for i in range(blocks):
                fh.seek(i * step)
                digest.update(fh.read(block_size))
    return digest.hexdigest()


def probe_duration(path: str | Path) -> float | None:
    """Cheap duration read without decoding the whole file."""
    path = Path(path)
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return float(info.frames) / info.samplerate
    except Exception:
        pass
    meta = _ffprobe_metadata(path)
    try:
        return float(meta["duration"])  # ffprobe format tag
    except (KeyError, ValueError):
        return None
