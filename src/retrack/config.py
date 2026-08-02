"""Settings and filesystem layout.

Settings live in a TOML file under the platform config dir and are merged over
the dataclass defaults, so a partial/older file always loads. Anything the user
has not touched keeps the default, and unknown keys are preserved on save so a
newer RETRACK does not destroy a future field.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - 3.10
    tomllib = None  # type: ignore[assignment]

from retrack.version import APP_SLUG

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def _platform_dirs() -> tuple[Path, Path, Path]:
    """Return ``(config, cache, data)`` base directories."""
    try:
        from platformdirs import user_cache_dir, user_config_dir, user_data_dir

        return (
            Path(user_config_dir(APP_SLUG, appauthor=False)),
            Path(user_cache_dir(APP_SLUG, appauthor=False)),
            Path(user_data_dir(APP_SLUG, appauthor=False)),
        )
    except ModuleNotFoundError:  # pragma: no cover
        home = Path.home() / f".{APP_SLUG}"
        return home / "config", home / "cache", home / "data"


@dataclass(slots=True)
class Paths:
    """Every directory RETRACK writes to.

    Set ``RETRACK_HOME`` to make the whole install portable (useful for a USB
    stick you carry to a gig).
    """

    root: Path
    config: Path
    cache: Path
    data: Path
    models: Path
    workspace: Path
    projects: Path
    stems: Path
    renders: Path
    reports: Path
    logs: Path
    reference_db: Path
    plugin_db: Path
    presets: Path
    setlists: Path
    recordings: Path

    @classmethod
    def create(cls, home: Path | None = None) -> Paths:
        env_home = os.environ.get("RETRACK_HOME")
        if home is None and env_home:
            home = Path(env_home).expanduser()

        if home is not None:
            home = home.expanduser().resolve()
            config = home / "config"
            cache = home / "cache"
            data = home / "data"
            root = home
        else:
            config, cache, data = _platform_dirs()
            root = data

        workspace = data / "workspace"
        paths = cls(
            root=root,
            config=config,
            cache=cache,
            data=data,
            models=data / "models",
            workspace=workspace,
            projects=workspace / "projects",
            stems=workspace / "stems",
            renders=workspace / "renders",
            reports=workspace / "reports",
            logs=data / "logs",
            reference_db=data / "reference" / "fingerprints.sqlite",
            plugin_db=data / "plugins.sqlite",
            presets=data / "presets",
            setlists=data / "setlists",
            recordings=workspace / "recordings",
        )
        paths.ensure()
        return paths

    def ensure(self) -> None:
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if not isinstance(value, Path):
                continue
            target = value.parent if value.suffix else value
            try:
                target.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

    def analysis_cache(self, audio_key: str) -> Path:
        """Cache directory for one analysed file, keyed by content hash."""
        d = self.cache / "analysis" / audio_key
        d.mkdir(parents=True, exist_ok=True)
        return d


# ---------------------------------------------------------------------------
# Settings sections
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AudioSettings:
    #: Analysis sample rate. 44100 keeps cymbals honest; librosa's 22050 default
    #: throws away everything above 11 kHz, which ruins hi-hat classification.
    analysis_sr: int = 44100
    #: Playback/render sample rate for the live engine.
    playback_sr: int = 44100
    #: STFT frame size used across the analysis pipeline.
    n_fft: int = 2048
    hop_length: int = 512
    #: Realtime block size. 512 @ 44.1 kHz ≈ 11.6 ms — safe on WASAPI.
    block_size: int = 512
    #: ``None`` → system default device.
    output_device: str | int | None = None
    input_device: str | int | None = None
    #: "wasapi" | "asio" | "directsound" | "auto"
    driver: str = "auto"
    exclusive_mode: bool = False
    mono_analysis: bool = True
    normalize_on_load: bool = False
    target_lufs: float = -14.0


@dataclass(slots=True)
class AnalysisSettings:
    #: "auto" picks the best installed backend; the others force one.
    beat_backend: str = "auto"  # auto | madmom | builtin
    key_backend: str = "auto"  # auto | builtin
    separation_backend: str = "auto"  # auto | demucs | spectral | none
    transcription_backend: str = "auto"  # auto | basic_pitch | builtin
    demucs_model: str = "htdemucs"
    demucs_shifts: int = 1
    demucs_segment: int = 7
    #: Number of stems: 2 (vocals/inst), 4 (drums/bass/other/vocals), 6 (+piano/guitar)
    stem_count: int = 4
    tempo_min: float = 60.0
    tempo_max: float = 200.0
    #: Electronic music is overwhelmingly 4/4; bias the meter tracker.
    assume_four_four: bool = True
    detect_time_signature: bool = True
    structure_min_segment_bars: int = 4
    chord_vocabulary: str = "extended"  # triads | sevenths | extended
    transcribe_lyrics: bool = True
    whisper_model: str = "auto"
    cache_enabled: bool = True
    max_duration_s: float = 1800.0


@dataclass(slots=True)
class AISettings:
    enabled: bool = True
    #: The advisor always runs its deterministic rule engine. The LLM only
    #: rewrites/expands the findings into prose — it never invents numbers.
    use_llm: bool = True
    llm_model_path: str | None = None
    llm_context: int = 8192
    llm_gpu_layers: int = -1  # -1 → offload everything that fits
    llm_threads: int = 0  # 0 → physical core count
    llm_temperature: float = 0.3
    llm_max_tokens: int = 1024
    #: Language for generated prose. "auto" follows the UI language.
    language: str = "auto"
    allow_model_download: bool = True


@dataclass(slots=True)
class AuthorshipSettings:
    #: Windowed fingerprint comparison length, in seconds.
    match_window_s: float = 6.0
    match_hop_s: float = 1.0
    #: Minimum aligned-hash count for a candidate to be reported.
    min_hash_matches: int = 12
    #: Weights for the composite originality score. Must sum to 1.0.
    weight_melodic: float = 0.28
    weight_harmonic: float = 0.20
    weight_rhythmic: float = 0.17
    weight_timbral: float = 0.20
    weight_structural: float = 0.15
    #: Enable an *optional* AcoustID lookup. Requires the user's own free key.
    use_acoustid: bool = False
    acoustid_api_key: str | None = None
    #: Directory of audio the user owns/licenses, indexed as the comparison set.
    reference_folders: list[str] = field(default_factory=list)


@dataclass(slots=True)
class LiveSettings:
    deck_count: int = 4
    #: Master tempo for the sync clock; 0 → follow the first loaded deck.
    master_bpm: float = 0.0
    keylock_default: bool = True
    quantize_default: bool = True
    quantize_beats: float = 1.0
    crossfader_curve: str = "smooth"  # sharp | smooth | constant_power
    filter_type: str = "ladder"  # ladder | biquad
    #: Auto-record every performance to workspace/recordings.
    record_sets: bool = True
    limiter_ceiling_db: float = -0.3
    #: Panic key mapping is intentionally not user-editable in a gig context.
    show_bpm_as_integer: bool = False


@dataclass(slots=True)
class LearnSettings:
    #: Guitar-Hero lane count. 5 mirrors the classic layout; 8 maps a full bar.
    lanes: int = 5
    #: Seconds of look-ahead visible on the highway.
    lookahead_s: float = 3.0
    #: Timing windows in milliseconds, tightest first.
    window_perfect_ms: float = 35.0
    window_good_ms: float = 70.0
    window_ok_ms: float = 130.0
    metronome: bool = True
    count_in_bars: int = 1
    playback_rate: float = 1.0
    show_key_hints: bool = True
    #: Difficulty gates how many simultaneous events are shown.
    difficulty: str = "beginner"  # beginner | intermediate | pro


@dataclass(slots=True)
class PluginSettings:
    enabled: bool = True
    scan_paths: list[str] = field(default_factory=list)
    #: Scanning runs each plugin in a subprocess; a crash blacklists it.
    blacklist: list[str] = field(default_factory=list)
    scan_timeout_s: float = 20.0
    prefer_clap: bool = True
    load_native_python_plugins: bool = True


@dataclass(slots=True)
class UISettings:
    theme: str = "midnight"  # midnight | graphite | highvis
    language: str = "pt_BR"  # pt_BR | en
    #: 0 → let Qt decide from the OS DPI.
    ui_scale: float = 0.0
    waveform_style: str = "spectral"  # spectral | rms | peak
    show_tooltips: bool = True
    confirm_on_exit_during_set: bool = True
    fps_target: int = 60
    #: Big-fonts, high-contrast mode for a dark stage.
    stage_mode: bool = False


@dataclass(slots=True)
class Settings:
    paths: Paths = field(default_factory=Paths.create)
    audio: AudioSettings = field(default_factory=AudioSettings)
    analysis: AnalysisSettings = field(default_factory=AnalysisSettings)
    ai: AISettings = field(default_factory=AISettings)
    authorship: AuthorshipSettings = field(default_factory=AuthorshipSettings)
    live: LiveSettings = field(default_factory=LiveSettings)
    learn: LearnSettings = field(default_factory=LearnSettings)
    plugins: PluginSettings = field(default_factory=PluginSettings)
    ui: UISettings = field(default_factory=UISettings)
    #: Fields from a newer version we do not understand yet, kept verbatim.
    _unknown: dict[str, Any] = field(default_factory=dict, repr=False)

    # -- persistence --------------------------------------------------------
    @property
    def config_file(self) -> Path:
        return self.paths.config / "settings.toml"

    _SECTIONS = ("audio", "analysis", "ai", "authorship", "live", "learn", "plugins", "ui")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self._unknown)
        for name in self._SECTIONS:
            section = getattr(self, name)
            out[name] = {f.name: getattr(section, f.name) for f in dataclasses.fields(section)}
        return out

    def apply_dict(self, raw: dict[str, Any]) -> list[str]:
        """Merge *raw* over the current values. Returns a list of warnings."""
        warnings: list[str] = []
        for key, value in raw.items():
            if key not in self._SECTIONS:
                self._unknown[key] = value
                continue
            section = getattr(self, key)
            valid = {f.name for f in dataclasses.fields(section)}
            if not isinstance(value, dict):
                warnings.append(f"[{key}] should be a table, ignoring")
                continue
            for sub_key, sub_value in value.items():
                if sub_key not in valid:
                    warnings.append(f"unknown option {key}.{sub_key}, ignoring")
                    continue
                try:
                    setattr(section, sub_key, sub_value)
                except Exception as exc:  # frozen/validated fields
                    warnings.append(f"{key}.{sub_key}: {exc}")
        return warnings

    def save(self) -> Path:
        path = self.config_file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_to_toml(self.to_dict()), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> Settings:
        settings = cls()
        target = path or settings.config_file
        if target.exists() and tomllib is not None:
            try:
                raw = tomllib.loads(target.read_text(encoding="utf-8"))
            except Exception:
                raw = {}
            settings.apply_dict(raw)
        return settings

    def validate(self) -> list[str]:
        """Return human-readable problems. Never raises — the app must start."""
        problems: list[str] = []
        a = self.authorship
        total = (
            a.weight_melodic
            + a.weight_harmonic
            + a.weight_rhythmic
            + a.weight_timbral
            + a.weight_structural
        )
        if abs(total - 1.0) > 1e-6:
            problems.append(
                f"authorship weights sum to {total:.3f}, expected 1.0 — scores will be rescaled"
            )
        if self.analysis.tempo_min >= self.analysis.tempo_max:
            problems.append("analysis.tempo_min must be below analysis.tempo_max")
        if self.audio.block_size & (self.audio.block_size - 1):
            problems.append("audio.block_size should be a power of two")
        if self.learn.lanes < 3:
            problems.append("learn.lanes below 3 makes the highway unreadable")
        return problems


# ---------------------------------------------------------------------------
# Minimal TOML writer (stdlib has a reader but no writer)
# ---------------------------------------------------------------------------


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return '""'  # TOML has no null; empty string is our sentinel
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _to_toml(data: dict[str, Any]) -> str:
    lines = [
        "# RETRACK Studio settings",
        "# Delete this file to restore defaults. Unknown keys are preserved.",
        "",
    ]
    for section, values in data.items():
        if not isinstance(values, dict):
            continue
        lines.append(f"[{section}]")
        for key, value in values.items():
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Process-wide accessor
# ---------------------------------------------------------------------------

_SETTINGS: Settings | None = None


def get_settings() -> Settings:
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings.load()
    return _SETTINGS


def set_settings(settings: Settings) -> None:
    """Replace the process-wide settings (used by tests and the CLI)."""
    global _SETTINGS
    _SETTINGS = settings


def reset_settings() -> Settings:
    global _SETTINGS
    _SETTINGS = None
    return get_settings()
