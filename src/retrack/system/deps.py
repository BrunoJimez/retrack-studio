"""Capability matrix: which optional dependency is present, and what breaks without it.

The whole program is written against this module rather than against
``try: import x``. That keeps the degradation story in one place and lets
``retrack doctor`` and the UI's status bar show the user exactly what they gain
by installing each extra.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import shutil
from dataclasses import dataclass, field
from functools import lru_cache

from retrack.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class Capability:
    key: str
    label: str
    #: Python module that must be importable, or ``None`` for binary-only checks.
    module: str | None
    #: Executable that must be on PATH, or ``None``.
    binary: str | None
    #: pip extra that installs it, e.g. ``"ai"``.
    extra: str | None
    license: str
    what_it_enables: str
    #: What RETRACK does instead when it is missing.
    fallback: str
    #: True when the program is unusable without it.
    required: bool = False

    available: bool = field(default=False, init=False)
    version: str | None = field(default=None, init=False)
    #: Free-form note from the probe: resolved path, or why it failed.
    detail: str | None = field(default=None, init=False)

    @property
    def install_hint(self) -> str:
        if self.binary and not self.module:
            return _BINARY_HINTS.get(self.binary, f"install `{self.binary}` and put it on PATH")
        if self.extra:
            return f'pip install -e ".[{self.extra}]"'
        return f"pip install {self.module}"


_BINARY_HINTS = {
    "ffmpeg": "winget install Gyan.FFmpeg  (or: choco install ffmpeg / apt install ffmpeg)",
    "fpcalc": "winget install acoustid.chromaprint  (or download from acoustid.org/chromaprint)",
    "lilypond": "winget install LilyPond.LilyPond  (or: apt install lilypond)",
}


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------

CAPABILITIES: tuple[Capability, ...] = (
    # -- core ---------------------------------------------------------------
    Capability(
        "numpy", "NumPy", "numpy", None, None, "BSD-3-Clause",
        "all numeric processing", "nothing — hard requirement", required=True,
    ),
    Capability(
        "scipy", "SciPy", "scipy", None, None, "BSD-3-Clause",
        "filter design, resampling, peak finding", "nothing — hard requirement", required=True,
    ),
    Capability(
        "librosa", "librosa", "librosa", None, None, "ISC",
        "STFT/CQT, chroma, onset strength, HPSS, tempogram",
        "nothing — hard requirement", required=True,
    ),
    Capability(
        "soundfile", "SoundFile", "soundfile", None, None, "BSD-3-Clause + LGPL libsndfile",
        "reading and writing WAV/FLAC/OGG", "nothing — hard requirement", required=True,
    ),
    Capability(
        "mido", "mido", "mido", None, None, "MIT",
        "MIDI export of the reconstructed parts", "MIDI export disabled",
    ),
    # -- interface ----------------------------------------------------------
    Capability(
        "pyside6", "PySide6 (Qt)", "PySide6", None, "gui", "LGPL-3.0",
        "the graphical console: decks, arrangement, learn highway",
        "CLI-only mode (`retrack analyze`, `retrack report`) still works fully",
    ),
    Capability(
        "pyqtgraph", "pyqtgraph", "pyqtgraph", None, "gui", "MIT",
        "GPU-accelerated waveform and spectrum drawing",
        "a slower pure-QPainter renderer is used instead",
    ),
    # -- realtime -----------------------------------------------------------
    Capability(
        "sounddevice", "sounddevice / PortAudio", "sounddevice", None, "live", "MIT",
        "audio playback, live decks, performance recording",
        "analysis and export work; nothing can be auditioned",
    ),
    Capability(
        "rtmidi", "python-rtmidi", "rtmidi", None, "live", "MIT",
        "DJ controller input, MIDI clock out",
        "controllers cannot be used; on-screen control only",
    ),
    # -- neural -------------------------------------------------------------
    Capability(
        "torch", "PyTorch", "torch", None, "ai", "BSD-3-Clause",
        "runs Demucs and the neural beat/structure models",
        "classical DSP paths are used for everything",
    ),
    Capability(
        "demucs", "Demucs / HTDemucs", "demucs", None, "ai", "MIT (weights MIT)",
        "high-quality 4/6-stem separation (~9 dB SDR on vocals)",
        "median-filtering + harmonic/percussive spectral masking (usable, ~4-5 dB SDR)",
    ),
    Capability(
        "basic_pitch", "Basic Pitch", "basic_pitch", None, "ai", "Apache-2.0",
        "polyphonic audio-to-MIDI transcription of melodic stems",
        "built-in CQT salience + note tracker (monophonic-leaning)",
    ),
    Capability(
        "faster_whisper", "faster-whisper", "faster_whisper", None, "ai", "MIT",
        "lyric transcription with word-level timestamps",
        "lyric section of reports is omitted",
    ),
    Capability(
        "onnxruntime", "ONNX Runtime", "onnxruntime", None, "ai", "MIT",
        "runs Basic Pitch and other ONNX models without torch",
        "those models are skipped",
    ),
    # -- MIR upgrades -------------------------------------------------------
    Capability(
        "madmom", "madmom", "madmom", None, "mir", "BSD-3-Clause (academic clause)",
        "state-of-the-art RNN+DBN beat/downbeat tracking",
        "built-in tempogram + dynamic-programming beat tracker",
    ),
    Capability(
        "music21", "music21", "music21", None, "reports", "BSD-3-Clause",
        "MusicXML score generation and harmonic analysis cross-checks",
        "score export limited to MIDI and a text chord chart",
    ),
    Capability(
        "reportlab", "ReportLab", "reportlab", None, "reports", "BSD-3-Clause",
        "PDF report generation",
        "HTML and Markdown reports only (print to PDF from the browser)",
    ),
    Capability(
        "matplotlib", "Matplotlib", "matplotlib", None, None, "PSF/BSD-compatible",
        "report figures: waveform, spectrogram, key wheel, originality charts",
        "reports are generated without figures",
    ),
    # -- plugins ------------------------------------------------------------
    Capability(
        "pedalboard", "pedalboard (VST3/AU host)", "pedalboard", None, "plugins", "GPL-3.0",
        "loading your VST3/CLAP/AU effects and instruments",
        "RETRACK's built-in DSP effects only",
    ),
    # -- LLM ----------------------------------------------------------------
    Capability(
        "llama_cpp", "llama-cpp-python", "llama_cpp", None, "llm", "MIT (weights vary)",
        "the AI advisor writes prose explanations of the analysis",
        "the rule-based advisor still produces the full structured findings",
    ),
    # -- external binaries --------------------------------------------------
    Capability(
        "ffmpeg", "FFmpeg", None, "ffmpeg", None, "LGPL-2.1+/GPL-2+",
        "decoding MP3, M4A, AAC, Opus, WMA and audio from video",
        "only formats libsndfile handles (WAV, FLAC, OGG, AIFF)",
    ),
    Capability(
        "fpcalc", "Chromaprint (fpcalc)", None, "fpcalc", None, "LGPL-2.1+",
        "an industry-standard fingerprint alongside RETRACK's own",
        "RETRACK's built-in constellation fingerprint (self-contained, no external DB)",
    ),
    Capability(
        "lilypond", "LilyPond", None, "lilypond", None, "GPL-3.0",
        "engraved, publication-quality score PDFs",
        "score PDF is rendered by ReportLab (functional, less beautiful)",
    ),
)

_BY_KEY = {c.key: c for c in CAPABILITIES}


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------


def _module_available(name: str) -> tuple[bool, str | None]:
    """Check importability without executing the module where possible.

    ``find_spec`` avoids paying torch's multi-second import just to answer
    "is it installed?". Version comes from package metadata for the same reason.
    """
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return False, None
    if spec is None:
        return False, None
    version = None
    for dist_name in (name, name.replace("_", "-")):
        try:
            version = importlib.metadata.version(dist_name)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    return True, version


@dataclass(slots=True)
class CapabilityReport:
    capabilities: list[Capability]

    def get(self, key: str) -> Capability:
        for c in self.capabilities:
            if c.key == key:
                return c
        raise KeyError(key)

    def has(self, key: str) -> bool:
        try:
            return self.get(key).available
        except KeyError:
            return False

    @property
    def missing_required(self) -> list[Capability]:
        return [c for c in self.capabilities if c.required and not c.available]

    @property
    def available_keys(self) -> set[str]:
        return {c.key for c in self.capabilities if c.available}

    def missing_by_extra(self) -> dict[str, list[Capability]]:
        groups: dict[str, list[Capability]] = {}
        for c in self.capabilities:
            if c.available or c.required:
                continue
            groups.setdefault(c.extra or "external", []).append(c)
        return groups

    def summary_lines(self) -> list[str]:
        lines = []
        for c in self.capabilities:
            mark = "OK  " if c.available else "--  "
            version = f" {c.version}" if c.version else ""
            lines.append(f"{mark}{c.label}{version}")
            if not c.available:
                lines.append(f"      enables : {c.what_it_enables}")
                lines.append(f"      fallback: {c.fallback}")
                lines.append(f"      install : {c.install_hint}")
        return lines


@lru_cache(maxsize=1)
def probe_capabilities() -> CapabilityReport:
    """Probe every capability once per process."""
    results: list[Capability] = []
    for template in CAPABILITIES:
        # Copy so the module-level constants stay pristine (tests re-probe).
        cap = Capability(
            template.key,
            template.label,
            template.module,
            template.binary,
            template.extra,
            template.license,
            template.what_it_enables,
            template.fallback,
            template.required,
        )
        ok = True
        detail = None
        if cap.module:
            found, version = _module_available(cap.module)
            cap.version = version
            ok = ok and found
            if not found:
                detail = f"module '{cap.module}' not importable"
        if cap.binary:
            path = shutil.which(cap.binary)
            ok = ok and path is not None
            if path:
                detail = path
            else:
                detail = f"'{cap.binary}' not on PATH"
        cap.available = ok
        cap.detail = detail
        results.append(cap)
    report = CapabilityReport(results)
    log.debug("capabilities available: %s", sorted(report.available_keys))
    return report


def has(key: str) -> bool:
    """Shorthand used throughout the codebase: ``if deps.has("demucs"):``."""
    return probe_capabilities().has(key)


def require(key: str) -> None:
    """Raise a *helpful* error when an optional dependency is genuinely needed."""
    report = probe_capabilities()
    cap = report.get(key)
    if cap.available:
        return
    raise RuntimeError(
        f"{cap.label} is required for this action but is not installed.\n"
        f"  It enables: {cap.what_it_enables}\n"
        f"  Install with: {cap.install_hint}\n"
        f"  License: {cap.license}"
    )


def describe_fallback(key: str) -> str:
    try:
        return probe_capabilities().get(key).fallback
    except KeyError:
        return "unknown"
