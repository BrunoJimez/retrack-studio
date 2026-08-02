"""Audio fingerprinting.

RETRACK carries its own constellation fingerprint rather than depending on an
external service. That is a deliberate constraint of this project: identifying
audio must work offline, with no API key, no per-query cost and no data
leaving the machine.

Algorithm
---------
The classic landmark/constellation approach (Wang, "An industrial-strength
audio search algorithm", ISMIR 2003):

1. Compute a spectrogram and find local peaks — points that dominate their
   time-frequency neighbourhood. Peaks survive EQ, compression, codec loss and
   level changes, which is exactly what a fingerprint needs.
2. Pair each peak with a few later peaks in a target zone. Each pair gives a
   hash of ``(f1, f2, Δt)`` — much more distinctive than any single peak.
3. Store ``hash -> offset``. Matching two tracks means finding hashes they
   share *and* checking that the time offsets are consistent: a real match
   produces a sharp spike in the offset histogram, coincidence does not.

That final consistency check is what makes this usable for plagiarism work.
Two unrelated tracks in the same genre share plenty of individual hashes;
only genuinely identical audio shares hashes that all line up at one offset.

Chromaprint's ``fpcalc`` is used *in addition* when available, since it is the
industry standard and enables optional AcoustID lookups.
"""

from __future__ import annotations

import hashlib
import shutil
import struct
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from retrack.logging_setup import get_logger

log = get_logger(__name__)

#: Fingerprinting sample rate. 11025 Hz keeps everything up to 5.5 kHz, which
#: is where the distinctive peaks live, and makes the FFT four times cheaper.
FP_SR = 11025
FP_NFFT = 1024
FP_HOP = 256

#: Peak-picking neighbourhood, in (frequency bins, time frames).
_PEAK_NEIGHBOURHOOD = (12, 12)
#: Target zone for pairing, in frames and bins.
_FAN_VALUE = 12
_MIN_TIME_DELTA = 1
_MAX_TIME_DELTA = 80


@dataclass(slots=True)
class Fingerprint:
    """A track's landmark hashes."""

    #: ``hash -> sorted list of frame offsets``
    hashes: dict[int, list[int]] = field(default_factory=dict)
    duration: float = 0.0
    frame_rate: float = FP_SR / FP_HOP
    peak_count: int = 0
    #: Chromaprint's compressed fingerprint, when fpcalc is installed.
    chromaprint: str | None = None
    source: str = ""

    @property
    def hash_count(self) -> int:
        return sum(len(v) for v in self.hashes.values())

    @property
    def density(self) -> float:
        """Hashes per second — a sanity check on fingerprint quality."""
        return self.hash_count / max(self.duration, 1e-6)

    def to_bytes(self) -> bytes:
        """Compact binary form for the reference database."""
        out = bytearray()
        out += struct.pack("<IfI", len(self.hashes), self.duration, self.peak_count)
        for key, offsets in self.hashes.items():
            out += struct.pack("<QH", key & 0xFFFFFFFFFFFFFFFF, min(len(offsets), 65535))
            for offset in offsets[:65535]:
                out += struct.pack("<I", offset)
        return bytes(out)

    @classmethod
    def from_bytes(cls, data: bytes) -> Fingerprint:
        count, duration, peaks = struct.unpack_from("<IfI", data, 0)
        cursor = struct.calcsize("<IfI")
        hashes: dict[int, list[int]] = {}
        for _ in range(count):
            key, n = struct.unpack_from("<QH", data, cursor)
            cursor += struct.calcsize("<QH")
            offsets = list(struct.unpack_from(f"<{n}I", data, cursor))
            cursor += 4 * n
            hashes[key] = offsets
        return cls(hashes=hashes, duration=duration, peak_count=peaks)


# ---------------------------------------------------------------------------
# Peak extraction
# ---------------------------------------------------------------------------


def spectral_peaks(
    y: np.ndarray, sr: int, *, amplitude_min: float = -55.0
) -> tuple[np.ndarray, np.ndarray]:
    """Find constellation peaks. Returns ``(frequency_bins, time_frames)``."""
    from retrack.audio.dsp import stft

    if sr != FP_SR:
        from retrack.audio.io import _resample

        y = _resample(y[np.newaxis, :], sr, FP_SR)[0]

    spec = np.abs(stft(y, FP_NFFT, FP_HOP))
    db = 20.0 * np.log10(np.maximum(spec, 1e-10))

    # A point is a peak when it equals the maximum of its neighbourhood.
    footprint = np.ones(_PEAK_NEIGHBOURHOOD, dtype=bool)
    local_max = ndimage.maximum_filter(db, footprint=footprint, mode="constant", cval=-200)
    peaks = (db == local_max) & (db > db.max() + amplitude_min)

    frequencies, frames = np.nonzero(peaks)
    order = np.argsort(frames)
    return frequencies[order], frames[order]


def _hash_pair(f1: int, f2: int, delta: int) -> int:
    """64-bit hash of a peak pair. Quantised so small deviations still match."""
    # Quantising frequency to 4-bin buckets and Δt to 2-frame buckets buys
    # robustness against pitch/tempo wobble at a small cost in specificity.
    packed = struct.pack("<HHH", (f1 // 4) & 0xFFFF, (f2 // 4) & 0xFFFF, (delta // 2) & 0xFFFF)
    return int.from_bytes(hashlib.blake2b(packed, digest_size=8).digest(), "little")


def build_fingerprint(
    y: np.ndarray,
    sr: int,
    *,
    source: str = "",
    fan_value: int = _FAN_VALUE,
    with_chromaprint: str | Path | None = None,
) -> Fingerprint:
    """Build a :class:`Fingerprint` for mono audio *y*."""
    frequencies, frames = spectral_peaks(y, sr)
    hashes: dict[int, list[int]] = defaultdict(list)

    n = frames.size
    for i in range(n):
        f1, t1 = int(frequencies[i]), int(frames[i])
        paired = 0
        for j in range(i + 1, n):
            delta = int(frames[j]) - t1
            if delta < _MIN_TIME_DELTA:
                continue
            if delta > _MAX_TIME_DELTA:
                break
            hashes[_hash_pair(f1, int(frequencies[j]), delta)].append(t1)
            paired += 1
            if paired >= fan_value:
                break

    fingerprint = Fingerprint(
        hashes={k: sorted(v) for k, v in hashes.items()},
        duration=y.size / sr,
        peak_count=int(n),
        source=source,
    )

    if with_chromaprint:
        fingerprint.chromaprint = chromaprint_fingerprint(with_chromaprint)

    log.info(
        "fingerprint: %d peaks, %d hashes (%.0f/s) over %.1f s",
        fingerprint.peak_count, fingerprint.hash_count,
        fingerprint.density, fingerprint.duration,
    )
    return fingerprint


# ---------------------------------------------------------------------------
# Chromaprint
# ---------------------------------------------------------------------------


def chromaprint_fingerprint(path: str | Path) -> str | None:
    """Run ``fpcalc`` if it is installed. Returns the compressed fingerprint."""
    fpcalc = shutil.which("fpcalc")
    if not fpcalc:
        return None
    try:
        proc = subprocess.run(
            [fpcalc, "-raw", "-json", str(path)],
            capture_output=True, text=True, timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            return None
        import json

        return json.loads(proc.stdout).get("fingerprint")
    except Exception as exc:
        log.debug("fpcalc failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FingerprintMatch:
    """One aligned region shared between two fingerprints."""

    #: Offset of the reference within the query, in seconds. Negative means
    #: the query starts partway into the reference.
    offset_s: float
    #: Number of hashes that agree at this offset.
    aligned_hashes: int
    #: Fraction of the query's hashes accounted for.
    coverage: float
    #: Time range in the query, in seconds.
    query_start: float
    query_end: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "offset_s": round(self.offset_s, 3),
            "aligned_hashes": self.aligned_hashes,
            "coverage": round(self.coverage, 4),
            "query_start": round(self.query_start, 2),
            "query_end": round(self.query_end, 2),
            "confidence": round(self.confidence, 4),
        }


def match_fingerprints(
    query: Fingerprint,
    reference: Fingerprint,
    *,
    min_aligned: int = 12,
    max_matches: int = 4,
) -> list[FingerprintMatch]:
    """Find aligned regions shared by two fingerprints.

    The histogram-of-offsets step is the crux. Shared hashes alone mean
    nothing — two techno tracks share thousands. What identifies real copying
    is that a *large number of them agree on the same time offset*, which only
    happens when the underlying audio is the same.
    """
    if not query.hashes or not reference.hashes:
        return []

    offsets: Counter[int] = Counter()
    offset_times: dict[int, list[int]] = defaultdict(list)

    for key, query_offsets in query.hashes.items():
        reference_offsets = reference.hashes.get(key)
        if not reference_offsets:
            continue
        for q in query_offsets:
            for r in reference_offsets:
                delta = q - r
                offsets[delta] += 1
                offset_times[delta].append(q)

    if not offsets:
        return []

    frame_rate = query.frame_rate
    matches: list[FingerprintMatch] = []

    # Merge neighbouring offset bins: a 1-frame smear is the same alignment.
    merged: Counter[int] = Counter()
    for delta, count in offsets.items():
        merged[delta // 2 * 2] += count

    total_hashes = max(query.hash_count, 1)
    accepted_ranges: list[tuple[float, float]] = []

    for delta, count in merged.most_common(max_matches * 8):
        if count < min_aligned:
            continue
        times = offset_times.get(delta, []) + offset_times.get(delta + 1, [])
        if not times:
            continue
        start = min(times) / frame_rate
        end = max(times) / frame_rate

        # Suppress offsets covering ground already claimed by a stronger one.
        #
        # Loop-based music aligns with itself at every multiple of the loop
        # length, so a single copied section produces a whole family of
        # secondary offset peaks. Reporting each as its own finding turns one
        # real result into a page of duplicates and inflates the coverage
        # figure past 100%. Keeping only the strongest match per region gives
        # one finding per genuinely distinct copied passage.
        span = max(end - start, 1e-6)
        overlapped = False
        for accepted_start, accepted_end in accepted_ranges:
            overlap = max(0.0, min(end, accepted_end) - max(start, accepted_start))
            if overlap / span > 0.5:
                overlapped = True
                break
        if overlapped:
            continue

        coverage = count / total_hashes

        # Confidence rises with both the absolute count and how much of the
        # query it explains; a 30-hash match over 5 seconds is strong, the
        # same 30 hashes spread over 5 minutes is not.
        span = max(end - start, 1e-6)
        density = count / span
        confidence = float(
            np.clip(
                0.35 * np.tanh(count / 60.0)
                + 0.35 * np.tanh(coverage * 12.0)
                + 0.30 * np.tanh(density / 25.0),
                0.0,
                0.99,
            )
        )
        matches.append(
            FingerprintMatch(
                offset_s=delta / frame_rate,
                aligned_hashes=count,
                coverage=coverage,
                query_start=start,
                query_end=end,
                confidence=confidence,
            )
        )
        accepted_ranges.append((start, end))
        if len(matches) >= max_matches:
            break

    matches.sort(key=lambda m: -m.aligned_hashes)
    return matches


def self_similarity_regions(
    fingerprint: Fingerprint, *, min_aligned: int = 20
) -> list[tuple[float, float, int]]:
    """Find where a track repeats itself.

    Useful for two things: confirming the structure analysis found real
    repeats, and detecting copy-paste production, where a "new" section is
    literally the same audio moved.
    """
    offsets: Counter[int] = Counter()
    for offsets_list in fingerprint.hashes.values():
        if len(offsets_list) < 2:
            continue
        for i in range(len(offsets_list)):
            for j in range(i + 1, len(offsets_list)):
                delta = offsets_list[j] - offsets_list[i]
                if delta > 0:
                    offsets[delta] += 1

    frame_rate = fingerprint.frame_rate
    return [
        (delta / frame_rate, count / max(fingerprint.hash_count, 1), count)
        for delta, count in offsets.most_common(8)
        if count >= min_aligned
    ]
