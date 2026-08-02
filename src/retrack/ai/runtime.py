"""Local LLM runtime — open weights, offline, zero cost.

Loads a GGUF model through llama-cpp-python, with GPU offload sized from the
hardware profile. Nothing here talks to a network at inference time.

The runtime is strictly optional. Everything RETRACK *knows* comes from
``retrack.ai.rules``; the model only turns those findings into prose. If it is
absent, the advisor falls back to templated text and the user loses fluency,
not information.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from retrack.logging_setup import get_logger
from retrack.system import deps
from retrack.system.hardware import HardwareProfile, probe_hardware
from retrack.system.model_selector import CATALOG, ModelCandidate

log = get_logger(__name__)

#: Where to look for GGUF files the user already has.
_COMMON_MODEL_DIRS = (
    "models", "gguf", ".cache/lm-studio/models", "AppData/Local/nomic.ai/GPT4All",
    ".ollama/models", "Documents/models",
)


@dataclass(slots=True)
class LLMConfig:
    model_path: Path
    context: int = 8192
    gpu_layers: int = -1
    threads: int = 0
    temperature: float = 0.3
    max_tokens: int = 1024
    seed: int = 0


def find_local_models(extra_dirs: list[Path] | None = None) -> list[Path]:
    """Scan the usual places for GGUF files the user has already downloaded."""
    from retrack.config import get_settings

    roots: list[Path] = [get_settings().paths.models]
    home = Path.home()
    roots.extend(home / d for d in _COMMON_MODEL_DIRS)
    roots.extend(extra_dirs or [])

    found: list[Path] = []
    for root in roots:
        try:
            if not root.exists():
                continue
            for path in root.rglob("*.gguf"):
                if path.is_file() and path.stat().st_size > 50_000_000:
                    found.append(path)
        except OSError:
            continue

    # Largest first: bigger quantisations of the same model are better.
    return sorted(set(found), key=lambda p: -p.stat().st_size)


def recommend_model(hardware: HardwareProfile | None = None) -> ModelCandidate | None:
    """The best open-weight LLM this machine can run."""
    hw = hardware or probe_hardware()
    budget = hw.usable_vram_gb or max(0.0, hw.ram_available_gb - 4.0)
    candidates = [
        c for c in CATALOG
        if c.task == "llm" and c.requires and (c.vram_gb <= budget or c.ram_gb <= budget)
    ]
    return max(candidates, key=lambda c: c.quality) if candidates else None


class LocalLLM:
    """Thin wrapper over llama.cpp. Loads lazily and never raises on failure."""

    def __init__(self, config: LLMConfig, hardware: HardwareProfile | None = None) -> None:
        self.config = config
        self.hardware = hardware or probe_hardware()
        self._model = None
        self._failed = False

    @property
    def available(self) -> bool:
        return not self._failed and deps.has("llama_cpp") and self.config.model_path.exists()

    def load(self) -> bool:
        if self._model is not None:
            return True
        if self._failed or not self.available:
            return False

        try:
            from llama_cpp import Llama
        except Exception as exc:
            log.info("llama-cpp-python not usable: %s", exc)
            self._failed = True
            return False

        gpu_layers = self.config.gpu_layers
        if gpu_layers == -1:
            # Offload everything only when there is real VRAM headroom;
            # a partial offload that overflows is slower than pure CPU.
            gpu_layers = -1 if self.hardware.usable_vram_gb >= 5.0 else 0
        threads = self.config.threads or self.hardware.recommended_threads

        try:
            log.info(
                "loading %s (context %d, gpu_layers %s, threads %d)",
                self.config.model_path.name, self.config.context, gpu_layers, threads,
            )
            self._model = Llama(
                model_path=str(self.config.model_path),
                n_ctx=self.config.context,
                n_gpu_layers=gpu_layers,
                n_threads=threads,
                seed=self.config.seed,
                verbose=False,
            )
            return True
        except Exception as exc:
            log.warning("could not load the local model: %s", exc)
            self._failed = True
            return False

    def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: list[str] | None = None,
    ) -> str | None:
        """Generate text. Returns ``None`` when no model is available."""
        if not self.load():
            return None
        assert self._model is not None

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self._model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=(
                    self.config.temperature if temperature is None else temperature
                ),
                stop=stop or [],
            )
            return response["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            log.warning("generation failed: %s", exc)
            return None

    def unload(self) -> None:
        self._model = None


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_INSTANCE: LocalLLM | None = None


def get_llm(*, refresh: bool = False) -> LocalLLM | None:
    """Build (once) the configured local LLM, or ``None`` if unavailable."""
    global _INSTANCE
    if _INSTANCE is not None and not refresh:
        return _INSTANCE

    from retrack.config import get_settings

    settings = get_settings()
    if not settings.ai.enabled or not settings.ai.use_llm:
        return None
    if not deps.has("llama_cpp"):
        log.info(
            "no local LLM: llama-cpp-python is not installed. The rule engine still "
            'produces every finding. Install with: pip install -e ".[llm]"'
        )
        return None

    path: Path | None = None
    if settings.ai.llm_model_path:
        candidate = Path(settings.ai.llm_model_path).expanduser()
        if candidate.exists():
            path = candidate
        else:
            log.warning("configured model not found: %s", candidate)

    if path is None:
        models = find_local_models()
        if models:
            path = models[0]
            log.info("using discovered model: %s", path.name)

    if path is None:
        recommended = recommend_model()
        if recommended:
            log.info(
                "no GGUF model found. For this machine the best free option is %s "
                "(%s, ~%.1f GB) — download it from %s and set ai.llm_model_path.",
                recommended.label, recommended.license, recommended.download_gb,
                recommended.source,
            )
        return None

    config = LLMConfig(
        model_path=path,
        context=settings.ai.llm_context,
        gpu_layers=settings.ai.llm_gpu_layers,
        threads=settings.ai.llm_threads,
        temperature=settings.ai.llm_temperature,
        max_tokens=settings.ai.llm_max_tokens,
    )
    _INSTANCE = LocalLLM(config)
    return _INSTANCE


def describe_runtime() -> dict:
    """What the AI panel shows about the current setup."""
    hardware = probe_hardware()
    recommended = recommend_model(hardware)
    models = find_local_models()
    return {
        "llama_cpp_installed": deps.has("llama_cpp"),
        "models_found": [str(p) for p in models[:8]],
        "recommended": (
            {
                "label": recommended.label,
                "license": recommended.license,
                "download_gb": recommended.download_gb,
                "source": recommended.source,
                "notes": recommended.notes,
            }
            if recommended
            else None
        ),
        "usable_vram_gb": hardware.usable_vram_gb,
        "threads": hardware.recommended_threads,
        "note": (
            "The rule engine computes every finding. A local model only rewrites them "
            "as prose — it never produces numbers, so its absence costs fluency, not "
            "information."
        ),
    }
