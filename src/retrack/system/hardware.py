"""Hardware probing.

Answers the question the rest of the program keeps asking: *how much can we
afford to compute here?* The profile drives model selection, thread counts,
Demucs segment sizes, realtime buffer suggestions and UI frame rate.

Everything is best-effort with layered fallbacks — a probe that fails leaves a
``None`` rather than raising, because the app must run on machines where
``nvidia-smi`` does not exist and WMI is locked down.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar

from retrack.logging_setup import get_logger

log = get_logger(__name__)

_GIB = 1024**3


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GPUInfo:
    name: str
    vendor: str  # nvidia | amd | intel | apple | unknown
    vram_mb: int | None = None
    driver: str | None = None
    compute_capability: str | None = None
    #: True when a usable compute backend (CUDA/ROCm/MPS/DirectML) is present.
    compute_ready: bool = False
    backend: str | None = None  # cuda | rocm | mps | directml | cpu

    @property
    def vram_gb(self) -> float | None:
        return round(self.vram_mb / 1024, 1) if self.vram_mb else None

    def __str__(self) -> str:
        vram = f", {self.vram_gb} GB VRAM" if self.vram_gb else ""
        backend = f", {self.backend}" if self.backend else ""
        return f"{self.name}{vram}{backend}"


@dataclass(slots=True)
class DiskInfo:
    mount: str
    total_gb: float
    free_gb: float
    #: Rough classification from a sequential read microbenchmark, or None.
    kind: str | None = None


@dataclass(slots=True)
class HardwareProfile:
    os_name: str
    os_version: str
    arch: str
    python_version: str

    cpu_name: str
    physical_cores: int
    logical_cores: int
    cpu_max_mhz: int | None
    cpu_features: list[str] = field(default_factory=list)

    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0

    gpus: list[GPUInfo] = field(default_factory=list)
    disks: list[DiskInfo] = field(default_factory=list)

    audio_apis: list[str] = field(default_factory=list)
    audio_output_devices: list[str] = field(default_factory=list)
    audio_input_devices: list[str] = field(default_factory=list)
    midi_inputs: list[str] = field(default_factory=list)
    midi_outputs: list[str] = field(default_factory=list)

    has_ffmpeg: bool = False
    has_fpcalc: bool = False
    has_lilypond: bool = False

    #: Overall tier: "minimal" | "standard" | "performance" | "workstation"
    tier: str = "standard"
    #: 0-100 composite score, used for ordering not for marketing.
    score: int = 0
    notes: list[str] = field(default_factory=list)

    # -- derived helpers ----------------------------------------------------
    @property
    def primary_gpu(self) -> GPUInfo | None:
        """The GPU we would actually run inference on."""
        ready = [g for g in self.gpus if g.compute_ready]
        pool = ready or self.gpus
        if not pool:
            return None
        return max(pool, key=lambda g: (g.compute_ready, g.vram_mb or 0))

    @property
    def usable_vram_gb(self) -> float:
        """VRAM we are willing to fill, leaving headroom for the OS/desktop."""
        gpu = self.primary_gpu
        if gpu is None or not gpu.compute_ready or not gpu.vram_mb:
            return 0.0
        total = gpu.vram_mb / 1024
        # Windows compositing + browser + our own Qt surface eat 1-1.5 GB.
        reserve = 1.5 if self.os_name == "Windows" else 1.0
        return max(0.0, round(total - reserve, 1))

    @property
    def recommended_threads(self) -> int:
        """Worker threads for DSP: leave one physical core for the UI."""
        return max(1, self.physical_cores - 1)

    @property
    def recommended_block_size(self) -> int:
        """Realtime audio block size that this CPU should sustain."""
        if self.physical_cores >= 8 and self.ram_total_gb >= 16:
            return 256
        if self.physical_cores >= 4:
            return 512
        return 1024

    def to_dict(self) -> dict:
        return asdict(self)

    def summary_lines(self) -> list[str]:
        gpu = self.primary_gpu
        lines = [
            f"OS          {self.os_name} {self.os_version} ({self.arch})",
            f"Python      {self.python_version}",
            f"CPU         {self.cpu_name}",
            f"            {self.physical_cores} cores / {self.logical_cores} threads"
            + (f" @ {self.cpu_max_mhz} MHz" if self.cpu_max_mhz else ""),
            f"RAM         {self.ram_total_gb:.1f} GB total, {self.ram_available_gb:.1f} GB free",
            f"GPU         {gpu if gpu else 'none detected'}",
        ]
        if self.usable_vram_gb:
            lines.append(f"Usable VRAM {self.usable_vram_gb:.1f} GB (after desktop reserve)")
        for d in self.disks[:3]:
            lines.append(f"Disk {d.mount:<6} {d.free_gb:.0f} GB free of {d.total_gb:.0f} GB")
        lines.append(
            "Tools       "
            + ", ".join(
                f"{n}={'yes' if v else 'no'}"
                for n, v in (
                    ("ffmpeg", self.has_ffmpeg),
                    ("fpcalc", self.has_fpcalc),
                    ("lilypond", self.has_lilypond),
                )
            )
        )
        lines.append(f"Tier        {self.tier.upper()}  (score {self.score}/100)")
        return lines


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


def _cpu_name() -> str:
    system = platform.system()
    if system == "Windows":
        name = os.environ.get("PROCESSOR_IDENTIFIER", "")
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except Exception:
            pass
        return name or platform.processor() or "unknown CPU"
    if system == "Darwin":
        out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        return out or platform.processor() or "Apple silicon"
    # Linux
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def _cpu_counts() -> tuple[int, int]:
    logical = os.cpu_count() or 1
    physical = logical
    try:
        import psutil  # optional; nice when present

        physical = psutil.cpu_count(logical=False) or logical
    except ModuleNotFoundError:
        system = platform.system()
        if system == "Windows":
            out = _run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | "
                    "Measure-Object -Property NumberOfCores -Sum).Sum",
                ]
            )
            if out and out.strip().isdigit():
                physical = int(out.strip())
        elif system == "Linux":
            try:
                text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
                ids = {
                    block.split("core id")[1].split("\n")[0]
                    for block in text.split("\n\n")
                    if "core id" in block
                }
                physical = len(ids) or logical
            except OSError:
                pass
        elif system == "Darwin":
            out = _run(["sysctl", "-n", "hw.physicalcpu"])
            if out and out.strip().isdigit():
                physical = int(out.strip())
    return max(1, physical), max(1, logical)


def _cpu_max_mhz() -> int | None:
    if platform.system() == "Windows":
        out = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).MaxClockSpeed | Select-Object -First 1",
            ]
        )
        if out and out.strip().isdigit():
            return int(out.strip())
    try:
        raw = Path("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq").read_text()
        return int(raw.strip()) // 1000
    except (OSError, ValueError):
        return None


def _cpu_features() -> list[str]:
    """SIMD flags that matter for llama.cpp / numpy performance."""
    features: list[str] = []
    system = platform.system()
    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("flags") or line.startswith("Features"):
                    flags = set(line.split(":", 1)[1].split())
                    for wanted in ("avx", "avx2", "avx512f", "fma", "f16c", "neon", "sse4_2"):
                        if wanted in flags:
                            features.append(wanted)
                    break
        except OSError:
            pass
    elif system == "Darwin":
        out = _run(["sysctl", "-n", "machdep.cpu.features"]) or ""
        leaf = _run(["sysctl", "-n", "machdep.cpu.leaf7_features"]) or ""
        flags = (out + " " + leaf).lower().split()
        for wanted in ("avx1.0", "avx2", "avx512f", "fma", "sse4.2"):
            if wanted in flags:
                features.append(wanted.replace("1.0", ""))
        if platform.machine() == "arm64":
            features.append("neon")
    elif system == "Windows":
        # Windows exposes very little; infer from the vendor/model string plus
        # an IsProcessorFeaturePresent probe for the AVX family.
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            # PF_AVX_INSTRUCTIONS_AVAILABLE = 39, PF_AVX2 = 40, PF_AVX512F = 41
            for code, name in ((39, "avx"), (40, "avx2"), (41, "avx512f")):
                if kernel32.IsProcessorFeaturePresent(code):
                    features.append(name)
        except Exception:
            pass
        if platform.machine().lower() in ("amd64", "x86_64"):
            features.append("sse4_2")
    return sorted(set(features))


# ---------------------------------------------------------------------------
# RAM
# ---------------------------------------------------------------------------


class _MemoryStatusEx(ctypes.Structure):
    # ctypes requires this exact name; it is part of the Structure protocol.
    _fields_: ClassVar = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _ram() -> tuple[float, float]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.total / _GIB, vm.available / _GIB
    except ModuleNotFoundError:
        pass

    system = platform.system()
    if system == "Windows":
        try:
            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return stat.ullTotalPhys / _GIB, stat.ullAvailPhys / _GIB
        except Exception:
            return 0.0, 0.0
    if system == "Darwin":
        total = _run(["sysctl", "-n", "hw.memsize"])
        total_gb = int(total) / _GIB if total and total.strip().isdigit() else 0.0
        return total_gb, total_gb * 0.5  # vm_stat parsing is not worth it here
    # Linux
    try:
        total = available = 0.0
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) / (1024 * 1024)
            elif line.startswith("MemAvailable:"):
                available = int(line.split()[1]) / (1024 * 1024)
        return total, available
    except OSError:
        return 0.0, 0.0


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


def _probe_nvidia() -> list[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus: list[GPUInfo] = []
    for line in (out or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            vram = int(float(parts[1]))
        except ValueError:
            vram = None
        gpus.append(
            GPUInfo(
                name=parts[0],
                vendor="nvidia",
                vram_mb=vram,
                driver=parts[2] if len(parts) > 2 else None,
                compute_capability=parts[3] if len(parts) > 3 else None,
                backend="cuda",
            )
        )
    return gpus


def _probe_windows_gpus() -> list[GPUInfo]:
    out = _run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress",
        ]
    )
    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        data = [data]
    gpus: list[GPUInfo] = []
    for item in data:
        name = str(item.get("Name") or "unknown GPU")
        lower = name.lower()
        vendor = (
            "nvidia"
            if "nvidia" in lower or "geforce" in lower or "quadro" in lower or "rtx" in lower
            else "amd"
            if "amd" in lower or "radeon" in lower
            else "intel"
            if "intel" in lower
            else "unknown"
        )
        raw_ram = item.get("AdapterRAM")
        vram = None
        if isinstance(raw_ram, (int, float)) and raw_ram > 0:
            vram = int(raw_ram) // (1024 * 1024)
            # Win32_VideoController.AdapterRAM is a signed 32-bit DWORD, so it
            # saturates at 4095 MB. Never trust it at/above that value.
            if vram >= 4000:
                vram = None
        gpus.append(
            GPUInfo(
                name=name,
                vendor=vendor,
                vram_mb=vram,
                driver=str(item.get("DriverVersion") or "") or None,
            )
        )
    return gpus


def _merge_gpus(primary: list[GPUInfo], secondary: list[GPUInfo]) -> list[GPUInfo]:
    """Prefer *primary* entries; append *secondary* ones we do not already have."""
    result = list(primary)
    known = {g.name.lower() for g in result}
    for gpu in secondary:
        if gpu.name.lower() in known:
            continue
        # nvidia-smi already reported it under a slightly different name?
        if gpu.vendor == "nvidia" and any(g.vendor == "nvidia" for g in result):
            continue
        result.append(gpu)
    return result


def _detect_compute_backend(gpus: list[GPUInfo]) -> None:
    """Mark which GPUs a tensor framework can actually use. Mutates in place."""
    backend: str | None = None
    device_names: list[str] = []
    try:
        import torch

        if torch.cuda.is_available():
            backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                device_names.append(props.name)
                for gpu in gpus:
                    if props.name.lower() in gpu.name.lower() or gpu.name.lower() in (
                        props.name.lower()
                    ):
                        gpu.compute_ready = True
                        gpu.backend = backend
                        gpu.vram_mb = gpu.vram_mb or props.total_memory // (1024 * 1024)
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            backend = "mps"
            for gpu in gpus:
                if gpu.vendor in ("apple", "unknown"):
                    gpu.compute_ready = True
                    gpu.backend = "mps"
    except Exception:
        pass

    if backend is None:
        # torch absent — still record a *likely* backend so the model planner
        # can tell the user "install torch and you get CUDA".
        for gpu in gpus:
            if gpu.vendor == "nvidia":
                gpu.backend = gpu.backend or "cuda"
            elif gpu.vendor == "amd":
                gpu.backend = gpu.backend or ("rocm" if platform.system() == "Linux" else "directml")

    # If torch found a CUDA device but name matching failed, trust torch.
    if backend in ("cuda", "rocm") and device_names and not any(g.compute_ready for g in gpus):
        for gpu in gpus:
            if gpu.vendor == "nvidia" or gpu.vendor == "amd":
                gpu.compute_ready = True
                gpu.backend = backend
                break


def _probe_gpus() -> list[GPUInfo]:
    gpus = _probe_nvidia()
    if platform.system() == "Windows":
        gpus = _merge_gpus(gpus, _probe_windows_gpus())
    elif platform.system() == "Linux":
        out = _run(["bash", "-lc", "lspci | grep -Ei 'vga|3d|display'"]) or ""
        extra = [
            GPUInfo(
                name=line.split(":", 2)[-1].strip(),
                vendor="nvidia"
                if "nvidia" in line.lower()
                else "amd"
                if "amd" in line.lower() or "radeon" in line.lower()
                else "intel"
                if "intel" in line.lower()
                else "unknown",
            )
            for line in out.splitlines()
            if line.strip()
        ]
        gpus = _merge_gpus(gpus, extra)
    elif platform.system() == "Darwin":
        gpus = [
            GPUInfo(name=f"Apple {platform.machine()} GPU", vendor="apple", backend="mps")
        ]
    _detect_compute_backend(gpus)
    return gpus


# ---------------------------------------------------------------------------
# Disks, audio, MIDI, external tools
# ---------------------------------------------------------------------------


def _probe_disks() -> list[DiskInfo]:
    disks: list[DiskInfo] = []
    candidates: list[str]
    if platform.system() == "Windows":
        candidates = [f"{chr(letter)}:\\" for letter in range(ord("A"), ord("Z") + 1)]
    else:
        candidates = ["/", str(Path.home())]
    seen: set[tuple[int, int]] = set()
    for mount in candidates:
        try:
            usage = shutil.disk_usage(mount)
        except OSError:
            continue
        fingerprint = (usage.total, usage.free)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        disks.append(
            DiskInfo(
                mount=mount,
                total_gb=round(usage.total / _GIB, 1),
                free_gb=round(usage.free / _GIB, 1),
            )
        )
    return disks


def _probe_audio() -> tuple[list[str], list[str], list[str]]:
    try:
        import sounddevice as sd
    except Exception:
        return [], [], []
    apis: list[str] = []
    outputs: list[str] = []
    inputs: list[str] = []
    try:
        apis = [str(api["name"]) for api in sd.query_hostapis()]
        for dev in sd.query_devices():
            name = str(dev["name"])
            api = apis[dev["hostapi"]] if dev["hostapi"] < len(apis) else "?"
            label = f"{name} [{api}]"
            if dev["max_output_channels"] > 0:
                outputs.append(label)
            if dev["max_input_channels"] > 0:
                inputs.append(label)
    except Exception as exc:
        log.debug("audio probe failed: %s", exc)
    return apis, outputs, inputs


def _probe_midi() -> tuple[list[str], list[str]]:
    try:
        import mido
    except Exception:
        return [], []
    try:
        return list(mido.get_input_names()), list(mido.get_output_names())
    except Exception as exc:
        log.debug("midi probe failed: %s", exc)
        return [], []


def _run(cmd: list[str], timeout: float = 12.0) -> str | None:
    """Run a helper command, returning stdout or ``None``. Never raises."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 and not proc.stdout:
        return None
    return proc.stdout


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _score_and_tier(profile: HardwareProfile) -> tuple[int, str, list[str]]:
    """Composite 0-100 score plus a coarse tier and actionable notes.

    Weights reflect what actually bottlenecks this workload: separation and
    transcription are GPU/VRAM bound, the classical MIR pipeline is CPU bound,
    and loading a full arrangement into the editor is RAM bound.
    """
    notes: list[str] = []
    vram = profile.usable_vram_gb
    gpu = profile.primary_gpu

    # GPU: 45 points. 8 GB usable is the practical sweet spot for this stack.
    if gpu is None:
        gpu_score = 0.0
        notes.append("No GPU detected — neural separation will run on CPU (slow but functional).")
    elif not gpu.compute_ready:
        gpu_score = 8.0
        if gpu.vendor == "nvidia":
            notes.append(
                f"{gpu.name} found but no CUDA-enabled torch. "
                "Run `python scripts/install_torch.py` for a ~10-20x separation speedup."
            )
        else:
            notes.append(f"{gpu.name} has no supported compute backend; CPU inference will be used.")
    else:
        gpu_score = min(45.0, 12.0 + vram * 4.5)

    # CPU: 30 points, weighted toward physical cores.
    cores = profile.physical_cores
    cpu_score = min(30.0, cores * 3.6)
    if "avx2" in profile.cpu_features:
        cpu_score = min(30.0, cpu_score + 3.0)
    elif profile.cpu_features and "avx" not in profile.cpu_features:
        notes.append("CPU lacks AVX — llama.cpp and numpy will be noticeably slower.")

    # RAM: 15 points.
    ram_score = min(15.0, profile.ram_total_gb * 0.9)
    if profile.ram_total_gb < 8:
        notes.append("Under 8 GB RAM: enable analysis.cache_enabled and analyse one track at a time.")
    elif profile.ram_total_gb < 20:
        notes.append(
            f"{profile.ram_total_gb:.0f} GB RAM is enough, but avoid running Demucs and a 7B "
            "LLM at the same time — RETRACK serialises them by default."
        )

    # Disk: 10 points, based on free space on the largest volume.
    free = max((d.free_gb for d in profile.disks), default=0.0)
    disk_score = min(10.0, free / 12.0)
    if free < 25:
        notes.append(
            f"Only {free:.0f} GB free. The full model set needs ~12 GB and stem renders "
            "add ~200 MB per track."
        )

    score = int(round(gpu_score + cpu_score + ram_score + disk_score))

    if score >= 78:
        tier = "workstation"
    elif score >= 58:
        tier = "performance"
    elif score >= 34:
        tier = "standard"
    else:
        tier = "minimal"

    if not profile.has_ffmpeg:
        notes.append(
            "FFmpeg not on PATH — only WAV/FLAC/OGG will load. Install it to read MP3/M4A/video."
        )
    if not profile.audio_output_devices:
        notes.append(
            "No audio output enumerated — install the [live] extra (sounddevice) for playback."
        )
    return score, tier, notes


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_CACHE: HardwareProfile | None = None


def probe_hardware(*, refresh: bool = False) -> HardwareProfile:
    """Build a :class:`HardwareProfile` for this machine.

    Cached for the process lifetime because the subprocess probes cost ~1 s.
    """
    global _CACHE
    if _CACHE is not None and not refresh:
        return _CACHE

    physical, logical = _cpu_counts()
    ram_total, ram_avail = _ram()
    apis, outputs, inputs = _probe_audio()
    midi_in, midi_out = _probe_midi()

    profile = HardwareProfile(
        os_name=platform.system() or "unknown",
        os_version=platform.version(),
        arch=platform.machine(),
        python_version=sys.version.split()[0],
        cpu_name=_cpu_name(),
        physical_cores=physical,
        logical_cores=logical,
        cpu_max_mhz=_cpu_max_mhz(),
        cpu_features=_cpu_features(),
        ram_total_gb=round(ram_total, 1),
        ram_available_gb=round(ram_avail, 1),
        gpus=_probe_gpus(),
        disks=_probe_disks(),
        audio_apis=apis,
        audio_output_devices=outputs,
        audio_input_devices=inputs,
        midi_inputs=midi_in,
        midi_outputs=midi_out,
        has_ffmpeg=shutil.which("ffmpeg") is not None,
        has_fpcalc=shutil.which("fpcalc") is not None,
        has_lilypond=shutil.which("lilypond") is not None,
    )
    profile.score, profile.tier, profile.notes = _score_and_tier(profile)
    _CACHE = profile
    log.info(
        "Hardware: %s / %d cores / %.1f GB RAM / %s -> tier %s",
        profile.cpu_name,
        profile.physical_cores,
        profile.ram_total_gb,
        profile.primary_gpu or "no GPU",
        profile.tier,
    )
    return profile
