"""Pick the best *free, open-weight* model for this machine.

Every candidate below is downloadable at no cost and runs locally. The catalog
records the license so the user can make an informed choice — RETRACK prints it
before any download and never downloads without consent.

The selection logic is deliberately conservative: it budgets against
*usable* VRAM (total minus a desktop reserve) and falls back through
quantisations before falling back to CPU. A wrong choice here means an
out-of-memory crash in the middle of a set, so we under-promise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from retrack.logging_setup import get_logger
from retrack.system.deps import probe_capabilities
from retrack.system.hardware import HardwareProfile, probe_hardware

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModelCandidate:
    key: str
    task: str
    label: str
    license: str
    #: Peak VRAM in GB when run on GPU. 0 → CPU-only model.
    vram_gb: float
    #: Peak system RAM in GB when run on CPU.
    ram_gb: float
    #: Download size in GB.
    download_gb: float
    #: Relative quality, 0-100, from published benchmarks (see docs/SCIENTIFIC_BASIS.md).
    quality: int
    #: Realtime factor on a mid-range GPU (lower is faster). 1.0 = realtime.
    speed_rtf: float
    source: str
    notes: str = ""
    #: Capability keys that must be available for this candidate to be usable.
    requires: tuple[str, ...] = ()


CATALOG: tuple[ModelCandidate, ...] = (
    # ---------------- source separation -----------------------------------
    ModelCandidate(
        "htdemucs_ft", "separation", "HTDemucs fine-tuned (4 stems)", "MIT",
        vram_gb=7.0, ram_gb=10.0, download_gb=1.0, quality=95, speed_rtf=0.55,
        source="https://github.com/adefossez/demucs",
        notes="Best open-source SDR for vocals (~9.2 dB). 4x slower than base htdemucs.",
        requires=("torch", "demucs"),
    ),
    ModelCandidate(
        "htdemucs", "separation", "HTDemucs (4 stems)", "MIT",
        vram_gb=3.5, ram_gb=6.0, download_gb=0.3, quality=90, speed_rtf=0.14,
        source="https://github.com/adefossez/demucs",
        notes="The sensible default: ~9.0 dB SDR, hybrid transformer.",
        requires=("torch", "demucs"),
    ),
    ModelCandidate(
        "htdemucs_6s", "separation", "HTDemucs 6 stems (+piano, guitar)", "MIT",
        vram_gb=4.5, ram_gb=7.0, download_gb=0.3, quality=86, speed_rtf=0.20,
        source="https://github.com/adefossez/demucs",
        notes="Adds piano/guitar stems. Piano stem is experimental and leaks.",
        requires=("torch", "demucs"),
    ),
    ModelCandidate(
        "mdx_extra_q", "separation", "MDX-Extra quantised", "MIT",
        vram_gb=2.2, ram_gb=4.0, download_gb=0.15, quality=84, speed_rtf=0.10,
        source="https://github.com/adefossez/demucs",
        notes="Strongest drums/bass of the Demucs family; small and quantised.",
        requires=("torch", "demucs"),
    ),
    ModelCandidate(
        "spectral_hpss", "separation", "RETRACK spectral separator (built-in)", "MIT",
        vram_gb=0.0, ram_gb=1.5, download_gb=0.0, quality=45, speed_rtf=0.02,
        source="retrack.analysis.separation",
        notes="Median-filter HPSS + multiband masking. No download, always available.",
    ),
    # ---------------- beat / structure ------------------------------------
    ModelCandidate(
        "madmom_dbn", "beats", "madmom RNN + DBN downbeat tracker",
        "BSD-3-Clause (academic clause)",
        vram_gb=0.0, ram_gb=1.5, download_gb=0.05, quality=92, speed_rtf=0.08,
        source="https://github.com/CPJKU/madmom",
        notes="Reference-standard offline beat/downbeat accuracy.",
        requires=("madmom",),
    ),
    ModelCandidate(
        "retrack_tempogram", "beats", "RETRACK tempogram tracker (built-in)", "MIT",
        vram_gb=0.0, ram_gb=0.5, download_gb=0.0, quality=76, speed_rtf=0.03,
        source="retrack.analysis.rhythm",
        notes="Multi-band onset fusion + comb-filter tempogram + Viterbi. "
              "Very strong on 4/4 electronic material specifically.",
    ),
    # ---------------- transcription ---------------------------------------
    ModelCandidate(
        "basic_pitch", "transcription", "Spotify Basic Pitch", "Apache-2.0",
        vram_gb=0.6, ram_gb=2.0, download_gb=0.02, quality=82, speed_rtf=0.05,
        source="https://github.com/spotify/basic-pitch",
        notes="Small, instrument-agnostic, polyphonic. Runs fine on CPU.",
        requires=("basic_pitch",),
    ),
    ModelCandidate(
        "retrack_cqt_amt", "transcription", "RETRACK CQT note tracker (built-in)", "MIT",
        vram_gb=0.0, ram_gb=0.8, download_gb=0.0, quality=58, speed_rtf=0.04,
        source="retrack.analysis.transcription",
        notes="Harmonic-sum salience + hysteresis note segmentation.",
    ),
    # ---------------- lyrics ----------------------------------------------
    ModelCandidate(
        "whisper_large_v3", "lyrics", "Whisper large-v3 (faster-whisper, int8_float16)", "MIT",
        vram_gb=4.7, ram_gb=8.0, download_gb=3.1, quality=95, speed_rtf=0.12,
        source="https://github.com/SYSTRAN/faster-whisper",
        notes="Best multilingual accuracy; handles sung vocals reasonably.",
        requires=("faster_whisper",),
    ),
    ModelCandidate(
        "whisper_medium", "lyrics", "Whisper medium (int8_float16)", "MIT",
        vram_gb=2.4, ram_gb=5.0, download_gb=1.5, quality=88, speed_rtf=0.07,
        source="https://github.com/SYSTRAN/faster-whisper",
        requires=("faster_whisper",),
    ),
    ModelCandidate(
        "whisper_small", "lyrics", "Whisper small (int8)", "MIT",
        vram_gb=1.0, ram_gb=2.5, download_gb=0.5, quality=78, speed_rtf=0.04,
        source="https://github.com/SYSTRAN/faster-whisper",
        requires=("faster_whisper",),
    ),
    ModelCandidate(
        "whisper_base", "lyrics", "Whisper base (int8)", "MIT",
        vram_gb=0.5, ram_gb=1.5, download_gb=0.15, quality=64, speed_rtf=0.02,
        source="https://github.com/SYSTRAN/faster-whisper",
        notes="Usable for spoken-word / rap; struggles with melodic singing.",
        requires=("faster_whisper",),
    ),
    ModelCandidate(
        "lyrics_disabled", "lyrics", "Lyrics transcription unavailable", "—",
        vram_gb=0.0, ram_gb=0.0, download_gb=0.0, quality=0, speed_rtf=0.0,
        source="retrack.analysis.lyrics",
        notes=(
            "There is no classical-DSP fallback for speech recognition, so this task "
            "is simply skipped and the report omits the lyrics section. Install the "
            "[ai] extra for faster-whisper."
        ),
    ),
    # ---------------- LLM advisor ------------------------------------------
    # Sized for Q4_K_M GGUF + KV cache at 8k context.
    ModelCandidate(
        "qwen2.5-14b-instruct-q4", "llm", "Qwen2.5 14B Instruct (Q4_K_M)", "Apache-2.0",
        vram_gb=10.5, ram_gb=12.0, download_gb=8.9, quality=90, speed_rtf=0.0,
        source="https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF",
        notes="Strong reasoning and solid Portuguese. Needs 12 GB+ VRAM.",
        requires=("llama_cpp",),
    ),
    ModelCandidate(
        "qwen2.5-7b-instruct-q4", "llm", "Qwen2.5 7B Instruct (Q4_K_M)", "Apache-2.0",
        vram_gb=5.6, ram_gb=8.0, download_gb=4.7, quality=82, speed_rtf=0.0,
        source="https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF",
        notes="Best quality-per-GB for an 8 GB card. Good Portuguese. Recommended default.",
        requires=("llama_cpp",),
    ),
    ModelCandidate(
        "mistral-7b-instruct-q4", "llm", "Mistral 7B Instruct v0.3 (Q4_K_M)", "Apache-2.0",
        vram_gb=5.2, ram_gb=8.0, download_gb=4.4, quality=76, speed_rtf=0.0,
        source="https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3",
        notes="Fully permissive, very fast, weaker at long structured output.",
        requires=("llama_cpp",),
    ),
    ModelCandidate(
        "phi-4-mini-q4", "llm", "Phi-4 mini (Q4_K_M)", "MIT",
        vram_gb=2.8, ram_gb=5.0, download_gb=2.4, quality=70, speed_rtf=0.0,
        source="https://huggingface.co/microsoft/phi-4-mini-instruct",
        notes="Punches above its size on technical explanation. MIT weights.",
        requires=("llama_cpp",),
    ),
    ModelCandidate(
        "qwen2.5-3b-instruct-q4", "llm", "Qwen2.5 3B Instruct (Q4_K_M)", "Qwen Research License",
        vram_gb=2.3, ram_gb=4.0, download_gb=2.0, quality=62, speed_rtf=0.0,
        source="https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF",
        notes="Runs comfortably on CPU. Research license — check before commercial use.",
        requires=("llama_cpp",),
    ),
    ModelCandidate(
        "rules_only", "llm", "RETRACK rule engine (no LLM)", "MIT",
        vram_gb=0.0, ram_gb=0.1, download_gb=0.0, quality=50, speed_rtf=0.0,
        source="retrack.ai.rules",
        notes="Deterministic expert system. Produces every finding; prose is templated. "
              "This is what generates the numbers even when an LLM is loaded.",
    ),
)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ModelChoice:
    task: str
    chosen: ModelCandidate
    device: str  # cuda | mps | cpu
    reason: str
    #: Better options that were rejected, with the reason, so the UI can say
    #: "install X / free up Y GB and you get Z".
    upgrades: list[tuple[ModelCandidate, str]] = field(default_factory=list)

    @property
    def estimated_minutes_per_track(self) -> float | None:
        """Rough wall-clock for a 4-minute track, or ``None`` for the LLM."""
        if self.chosen.speed_rtf <= 0:
            return None
        penalty = 1.0 if self.device != "cpu" else 8.0
        return round(4.0 * self.chosen.speed_rtf * penalty, 1)


@dataclass(slots=True)
class ModelPlan:
    hardware: HardwareProfile
    choices: dict[str, ModelChoice]
    total_download_gb: float
    warnings: list[str] = field(default_factory=list)

    def get(self, task: str) -> ModelChoice | None:
        return self.choices.get(task)

    def model_for(self, task: str) -> str | None:
        choice = self.choices.get(task)
        return choice.chosen.key if choice else None

    def summary_lines(self) -> list[str]:
        order = ("separation", "beats", "transcription", "lyrics", "llm")
        lines: list[str] = []
        for task in order:
            choice = self.choices.get(task)
            if choice is None:
                continue
            eta = choice.estimated_minutes_per_track
            eta_text = f"  ~{eta} min / 4-min track" if eta else ""
            lines.append(f"{task:<14} {choice.chosen.label}  [{choice.device}]{eta_text}")
            lines.append(f"{'':<14}   {choice.reason}")
            for cand, why in choice.upgrades[:2]:
                lines.append(f"{'':<14}   upgrade -> {cand.label}: {why}")
        if self.total_download_gb:
            lines.append(f"\nOne-time download for this plan: ~{self.total_download_gb:.1f} GB")
        return lines


def _candidates(task: str) -> list[ModelCandidate]:
    return [c for c in CATALOG if c.task == task]


def _fits(
    cand: ModelCandidate,
    usable_vram: float,
    usable_ram: float,
    available: set[str],
) -> tuple[bool, str, str]:
    """Return ``(usable, device, reason_if_not)``."""
    missing = [r for r in cand.requires if r not in available]
    if missing:
        return False, "cpu", f"needs {', '.join(missing)}"
    if cand.vram_gb > 0 and usable_vram >= cand.vram_gb:
        return True, "gpu", ""
    if cand.ram_gb <= usable_ram:
        if cand.vram_gb > 0:
            return True, "cpu", ""
        return True, "cpu", ""
    return (
        False,
        "cpu",
        f"needs {cand.vram_gb:.1f} GB VRAM or {cand.ram_gb:.1f} GB RAM; "
        f"you have {usable_vram:.1f} / {usable_ram:.1f} GB",
    )


def plan_models(
    hardware: HardwareProfile | None = None,
    *,
    tasks: tuple[str, ...] = ("separation", "beats", "transcription", "lyrics", "llm"),
    prefer_speed: bool = False,
) -> ModelPlan:
    """Choose one model per task.

    *prefer_speed* flips the objective from "best quality that fits" to
    "fastest that clears a quality floor" — what you want the day of a gig.
    """
    hw = hardware or probe_hardware()
    report = probe_capabilities()
    available = report.available_keys

    gpu = hw.primary_gpu
    usable_vram = hw.usable_vram_gb
    # Leave 3 GB for the OS, Qt, and the audio engine's buffers.
    usable_ram = max(0.5, hw.ram_available_gb - 3.0)

    device_name = "cpu"
    if gpu is not None and gpu.compute_ready:
        device_name = gpu.backend or "cuda"

    choices: dict[str, ModelChoice] = {}
    warnings: list[str] = []
    download = 0.0

    for task in tasks:
        pool = _candidates(task)
        if not pool:
            continue
        # Rank: quality first (or speed first), always preferring things that fit.
        if prefer_speed:
            pool_sorted = sorted(pool, key=lambda c: (c.speed_rtf, -c.quality))
        else:
            pool_sorted = sorted(pool, key=lambda c: (-c.quality, c.speed_rtf))

        chosen: ModelCandidate | None = None
        chosen_device = "cpu"
        rejected: list[tuple[ModelCandidate, str]] = []

        for cand in pool_sorted:
            ok, where, why = _fits(cand, usable_vram, usable_ram, available)
            if not ok:
                rejected.append((cand, why))
                continue
            chosen = cand
            chosen_device = device_name if (where == "gpu" and cand.vram_gb > 0) else "cpu"
            break

        if chosen is None:
            # There is always a built-in zero-dependency fallback per task
            # except "llm", where rules_only has no requirements either.
            builtin = next((c for c in pool if not c.requires), None)
            if builtin is None:
                warnings.append(f"No usable model for task '{task}'.")
                continue
            chosen, chosen_device = builtin, "cpu"

        if chosen.vram_gb > 0 and chosen_device == "cpu":
            reason = (
                f"fits in RAM ({chosen.ram_gb:.1f} GB) but not in {usable_vram:.1f} GB "
                "usable VRAM — running on CPU"
            )
        elif chosen_device != "cpu":
            reason = (
                f"best quality that fits {usable_vram:.1f} GB usable VRAM "
                f"(needs {chosen.vram_gb:.1f} GB)"
            )
        elif not chosen.requires:
            reason = "built-in fallback: no download, no GPU, always available"
        else:
            reason = "CPU inference"

        # Only report upgrades that are genuinely better than what we picked.
        upgrades = [(c, why) for c, why in rejected if c.quality > chosen.quality]

        choices[task] = ModelChoice(task, chosen, chosen_device, reason, upgrades)
        download += chosen.download_gb

    free_disk = max((d.free_gb for d in hw.disks), default=0.0)
    if download > free_disk * 0.5:
        warnings.append(
            f"This plan downloads ~{download:.1f} GB but only {free_disk:.0f} GB is free."
        )
    if usable_vram == 0.0 and gpu is not None and not gpu.compute_ready:
        warnings.append(
            f"{gpu.name} is present but unusable for compute. "
            "Run `python scripts/install_torch.py` to enable it."
        )

    plan = ModelPlan(hw, choices, round(download, 2), warnings)
    log.info(
        "Model plan (%s tier): %s",
        hw.tier,
        ", ".join(f"{t}={c.chosen.key}@{c.device}" for t, c in choices.items()),
    )
    return plan


def catalog_for_task(task: str) -> list[ModelCandidate]:
    """Public accessor so the UI can render the full menu with licenses."""
    return sorted(_candidates(task), key=lambda c: -c.quality)
