"""The analysis orchestrator.

Runs every stage in dependency order, caches the result on disk keyed by file
content, reports progress, and — importantly — never lets one stage's failure
destroy the whole analysis. A track whose lyric transcription crashes should
still give you the tempo, the key and the arrangement.

Stage order is dictated by what depends on what:

    rhythm  ->  everything (the bar grid is the coordinate system)
    separation -> tonal (bass stem), drums, transcription, sound design, mix
    tonal, structure, drums -> the reconstructed project
"""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from retrack.analysis.features import TrackAnalysis
from retrack.audio.io import AudioBuffer, audio_fingerprint_key, load_audio
from retrack.config import Settings, get_settings
from retrack.logging_setup import get_logger
from retrack.system.model_selector import ModelPlan, plan_models
from retrack.version import CACHE_SCHEMA_VERSION

log = get_logger(__name__)

ProgressCallback = Callable[[str, float], None]

#: Stages in execution order, with the fraction of total time each typically
#: takes. Used to drive a progress bar that does not lie.
STAGE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("load", 0.03),
    ("rhythm", 0.10),
    ("separation", 0.34),
    ("tonal", 0.14),
    ("structure", 0.06),
    ("drums", 0.06),
    ("transcription", 0.14),
    ("mix", 0.06),
    ("sound_design", 0.04),
    ("lyrics", 0.02),
    ("timbre", 0.01),
)


class AnalysisPipeline:
    """Runs the full analysis for one audio file."""

    def __init__(
        self,
        settings: Settings | None = None,
        plan: ModelPlan | None = None,
        *,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.plan = plan or plan_models()
        self._progress = progress
        self._completed = 0.0
        #: Kept after :meth:`analyze` so callers can render or export stems
        #: without separating twice.
        self.stems: dict[str, np.ndarray] = {}
        self.buffer: AudioBuffer | None = None

    # -- progress -----------------------------------------------------------
    def _emit(self, stage: str, fraction: float = 0.0) -> None:
        if self._progress is None:
            return
        weights = dict(STAGE_WEIGHTS)
        base = sum(w for name, w in STAGE_WEIGHTS if name != stage and self._is_done(name))
        total = base + weights.get(stage, 0.0) * fraction
        try:
            self._progress(stage, min(1.0, total))
        except Exception:
            pass

    def _is_done(self, stage: str) -> bool:
        return stage in self._done

    # -- caching ------------------------------------------------------------
    def _cache_path(self, key: str) -> Path:
        return self.settings.paths.analysis_cache(key) / "analysis.json"

    def _load_cache(self, key: str) -> dict | None:
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if data.get("schema_version") != CACHE_SCHEMA_VERSION:
            log.debug("cache schema %s is stale, ignoring", data.get("schema_version"))
            return None
        return data

    def _save_cache(self, key: str, analysis: TrackAnalysis) -> None:
        try:
            path = self._cache_path(key)
            path.write_text(
                json.dumps(analysis.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8"
            )
            log.debug("cached analysis at %s", path)
        except Exception as exc:
            log.debug("could not write cache: %s", exc)

    # -- stage runner -------------------------------------------------------
    # Positional-only up to the slash: stage functions take keyword arguments
    # of their own (``name=``, ``function=``), and without this they collide
    # with the runner's parameters.
    def _run_stage(
        self, _stage: str, _function: Callable, _analysis: TrackAnalysis, /, *args, **kwargs
    ):
        """Execute one stage, timing it and containing its failures."""
        self._emit(_stage, 0.0)
        started = time.time()
        try:
            result = _function(*args, **kwargs)
            _analysis.timings[_stage] = time.time() - started
            self._done.add(_stage)
            self._emit(_stage, 1.0)
            return result
        except Exception as exc:
            _analysis.timings[_stage] = time.time() - started
            message = f"{_stage} failed: {exc}"
            _analysis.warnings.append(message)
            log.warning("%s\n%s", message, traceback.format_exc(limit=3))
            self._done.add(_stage)
            self._emit(_stage, 1.0)
            return None

    # -- main ---------------------------------------------------------------
    def analyze(
        self,
        path: str | Path,
        *,
        use_cache: bool | None = None,
        write_stems: bool = False,
        skip: tuple[str, ...] = (),
    ) -> TrackAnalysis:
        """Analyse *path* and return a fully populated :class:`TrackAnalysis`."""
        path = Path(path).expanduser().resolve()
        self._done: set[str] = set()
        settings = self.settings
        cfg = settings.analysis

        if use_cache is None:
            use_cache = cfg.cache_enabled

        key = audio_fingerprint_key(path)
        if use_cache:
            cached = self._load_cache(key)
            if cached is not None:
                log.info("using cached analysis for %s", path.name)
                return _from_dict(cached)

        overall_started = time.time()

        # ---- load ---------------------------------------------------------
        self._emit("load", 0.0)
        buffer = load_audio(
            path,
            sr=settings.audio.analysis_sr,
            max_duration=cfg.max_duration_s,
            normalize=settings.audio.normalize_on_load,
        )
        self.buffer = buffer
        mono = buffer.mono()
        self._done.add("load")
        self._emit("load", 1.0)

        analysis = TrackAnalysis(
            source_path=str(path),
            duration=buffer.duration,
            sample_rate=buffer.sr,
            channels=buffer.channels,
            cache_key=key,
            metadata=dict(buffer.metadata),
            title=buffer.metadata.get("title", "") or path.stem,
            artist=buffer.metadata.get("artist", ""),
            analysed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

        device = "cpu"
        separation_choice = self.plan.get("separation")
        if separation_choice and separation_choice.device != "cpu":
            device = "cuda" if separation_choice.device in ("cuda", "rocm") else separation_choice.device

        # ---- rhythm -------------------------------------------------------
        if "rhythm" not in skip:
            from retrack.analysis.rhythm import analyze_rhythm

            analysis.rhythm = self._run_stage(
                "rhythm", analyze_rhythm, analysis,
                mono, buffer.sr,
                source_path=str(path),
                backend=cfg.beat_backend,
                bpm_min=cfg.tempo_min,
                bpm_max=cfg.tempo_max,
                assume_four_four=cfg.assume_four_four,
                detect_meter=cfg.detect_time_signature,
            )
        if analysis.rhythm:
            analysis.backends["rhythm"] = analysis.rhythm.bpm.method

        beats = analysis.rhythm.beats if analysis.rhythm else np.array([])
        downbeats = analysis.rhythm.downbeats if analysis.rhythm else np.array([])
        bar_duration = analysis.rhythm.bar_duration if analysis.rhythm else 2.0
        bpm = analysis.rhythm.bpm.value if analysis.rhythm else 0.0

        # ---- separation ---------------------------------------------------
        stems: dict[str, np.ndarray] = {}
        if "separation" not in skip and cfg.separation_backend != "none":
            from retrack.analysis.separation import separate

            model = self.plan.model_for("separation") or cfg.demucs_model
            if model.startswith("htdemucs") or model.startswith("mdx"):
                demucs_model = model
            else:
                demucs_model = cfg.demucs_model

            result = self._run_stage(
                "separation", separate, analysis,
                buffer,
                backend=cfg.separation_backend,
                model=demucs_model,
                device=device,
                stem_count=cfg.stem_count,
                shifts=cfg.demucs_shifts,
                segment=cfg.demucs_segment,
                output_dir=settings.paths.stems / key,
                write_files=write_stems,
            )
            if result:
                stems, info, backend_used = result
                analysis.stems = info
                analysis.backends["separation"] = backend_used
        self.stems = stems

        def stem_mono(name: str) -> np.ndarray | None:
            data = stems.get(name)
            if data is None:
                return None
            return data.mean(axis=0) if data.ndim == 2 else data

        # ---- tonal --------------------------------------------------------
        if "tonal" not in skip:
            from retrack.analysis.tonal import analyze_tonal

            analysis.tonal = self._run_stage(
                "tonal", analyze_tonal, analysis,
                mono, buffer.sr,
                beats=beats,
                downbeats=downbeats,
                bass_stem=stem_mono("bass"),
                vocabulary=cfg.chord_vocabulary,
            )
        if analysis.tonal:
            analysis.backends["tonal"] = analysis.tonal.key.method

        # ---- structure ----------------------------------------------------
        has_vocals = bool(
            analysis.stems.get("vocals") and analysis.stems["vocals"].energy_share > 0.04
        )
        stem_activity = {
            name: info.active_regions for name, info in analysis.stems.items()
        }
        if "structure" not in skip:
            from retrack.analysis.structure import analyze_structure

            analysis.structure = self._run_stage(
                "structure", analyze_structure, analysis,
                mono, buffer.sr,
                downbeats=downbeats,
                beats=beats,
                bar_duration=bar_duration,
                min_segment_bars=cfg.structure_min_segment_bars,
                has_vocals=has_vocals,
                stem_activity=stem_activity,
            )

        # ---- drums --------------------------------------------------------
        if "drums" not in skip:
            from retrack.analysis.drums import analyze_drums

            drum_source = stem_mono("drums")
            if drum_source is None:
                drum_source = mono
                analysis.warnings.append(
                    "no drum stem available — drums were transcribed from the full mix, "
                    "which increases false positives"
                )
            analysis.drums = self._run_stage(
                "drums", analyze_drums, analysis,
                drum_source, buffer.sr,
                downbeats=downbeats,
                bar_duration=bar_duration,
            )

        # ---- transcription ------------------------------------------------
        if "transcription" not in skip:
            from retrack.analysis.transcription import transcribe

            # Only transcribe stems that are actually audible. The separator
            # always emits every stem, including ones it found nothing for,
            # and running a note tracker over near-silence yields thousands of
            # phantom notes that then corrupt the sound-design estimates.
            loudest = max(
                (
                    s.loudness_lufs
                    for s in analysis.stems.values()
                    if np.isfinite(s.loudness_lufs)
                ),
                default=0.0,
            )
            melodic = []
            for candidate in ("bass", "other", "vocals", "piano", "guitar"):
                if candidate not in stems:
                    continue
                info = analysis.stems.get(candidate)
                # Relative, not absolute: a quiet track's real parts would fail
                # a fixed LUFS floor, while a loud track's separation residue
                # would pass it. 28 LU below the loudest stem is inaudible in
                # context regardless of the master's level.
                if info is not None and info.loudness_lufs < loudest - 28.0:
                    log.info(
                        "skipping transcription of '%s': %.1f LUFS is %.0f LU below the "
                        "loudest stem, so it is separation residue rather than a part",
                        candidate, info.loudness_lufs, loudest - info.loudness_lufs,
                    )
                    continue
                melodic.append(candidate)

            for index, name in enumerate(melodic):
                data = stem_mono(name)
                if data is None or float(np.max(np.abs(data))) < 1e-4:
                    continue
                self._emit("transcription", index / max(len(melodic), 1))
                result = self._run_stage(
                    f"transcription:{name}", transcribe, analysis,
                    data, buffer.sr,
                    name=name,
                    backend=cfg.transcription_backend,
                    beats=beats,
                    bar_duration=bar_duration,
                    max_polyphony=2 if name == "bass" else 5,
                )
                if result:
                    part, backend_used = result
                    if part.notes:
                        analysis.parts[name] = part
                        analysis.backends[f"transcription:{name}"] = backend_used
            self._done.add("transcription")

        # ---- mix ----------------------------------------------------------
        kick_times = np.array([])
        if analysis.drums:
            kick_times = np.array([h.time for h in analysis.drums.hits_of("kick")])
        if "mix" not in skip:
            from retrack.analysis.mixing import analyze_mix

            analysis.mix = self._run_stage(
                "mix", analyze_mix, analysis,
                buffer,
                stems=stems,
                kick_times=kick_times,
                bpm=bpm,
            )

        # ---- sound design -------------------------------------------------
        if "sound_design" not in skip:
            from retrack.analysis.sound_design import analyze_sound_design

            for name, part in analysis.parts.items():
                data = stem_mono(name)
                if data is None:
                    continue
                result = self._run_stage(
                    f"sound_design:{name}", analyze_sound_design, analysis,
                    data, buffer.sr,
                    stem_name=name,
                    notes=part.notes,
                    role=part.role,
                )
                if result:
                    analysis.sound_design.append(result)
            self._done.add("sound_design")

        # ---- lyrics -------------------------------------------------------
        if "lyrics" not in skip and cfg.transcribe_lyrics:
            from retrack.analysis.lyrics import transcribe_lyrics

            vocal = stem_mono("vocals")
            if vocal is not None:
                model_size = self.plan.model_for("lyrics") or "whisper_small"
                model_size = model_size.replace("whisper_", "").replace("_", "-")
                lyric_choice = self.plan.get("lyrics")
                lyric_device = lyric_choice.device if lyric_choice else "cpu"
                analysis.lyrics = self._run_stage(
                    "lyrics", transcribe_lyrics, analysis,
                    vocal, buffer.sr,
                    model_size=model_size,
                    device="cuda" if lyric_device in ("cuda", "rocm") else "cpu",
                )
                if analysis.lyrics:
                    analysis.backends["lyrics"] = analysis.lyrics.model

        # ---- timbre and genre ---------------------------------------------
        if "timbre" not in skip:
            from retrack.analysis.timbre import analyze_timbre, energy_level

            groove = analysis.drums.groove_name if analysis.drums else ""
            width = analysis.mix.stereo_width if analysis.mix else 0.0
            result = self._run_stage(
                "timbre", analyze_timbre, analysis,
                mono, buffer.sr,
                stereo_width=width,
                bpm=bpm,
                groove_name=groove,
            )
            if result:
                analysis.timbre, analysis.genre = result
                loudness = -14.0
                if analysis.mix and analysis.mix.loudness:
                    loudness = analysis.mix.loudness.get("integrated_lufs", -14.0)
                analysis.energy_level = energy_level(
                    analysis.timbre.band_balance,
                    analysis.rhythm.onset_rate if analysis.rhythm else 0.0,
                    loudness,
                )
                analysis.mood = _describe_mood(analysis)

        analysis.timings["total"] = time.time() - overall_started
        log.info(
            "analysis complete in %.1f s (%.1fx realtime): %s",
            analysis.timings["total"],
            analysis.duration / max(analysis.timings["total"], 1e-6),
            analysis.headline(),
        )

        if use_cache:
            self._save_cache(key, analysis)
        return analysis


# ---------------------------------------------------------------------------
# Mood
# ---------------------------------------------------------------------------


def _describe_mood(analysis: TrackAnalysis) -> list[str]:
    """A few adjectives combining key, energy and timbre."""
    mood: list[str] = []
    if analysis.tonal:
        mood.append("minor / darker" if analysis.tonal.key_mode == "minor" else "major / brighter")
    if analysis.energy_level > 0.72:
        mood.append("high energy")
    elif analysis.energy_level < 0.35:
        mood.append("laid back")
    if analysis.rhythm:
        if analysis.rhythm.bpm.value >= 140:
            mood.append("fast")
        elif analysis.rhythm.bpm.value <= 100:
            mood.append("slow")
        if analysis.rhythm.swing_ratio > 0.55:
            mood.append("swung / groovy")
    if analysis.timbre:
        mood.extend(analysis.timbre.descriptors[:2])
    return mood


# ---------------------------------------------------------------------------
# Cache deserialisation
# ---------------------------------------------------------------------------


def _from_dict(data: dict) -> TrackAnalysis:
    """Rebuild a :class:`TrackAnalysis` from cached JSON.

    Only the fields the UI, reports and exporters actually read are restored;
    heavy intermediate arrays (chroma, the onset envelope, the SSM) are not
    cached, and are recomputed on demand by whoever needs them. That keeps a
    cache entry at a few hundred kB instead of tens of megabytes.
    """
    from retrack.analysis.features import (
        Chord,
        DrumAnalysis,
        DrumHit,
        EffectGuess,
        Estimate,
        LyricLine,
        LyricsAnalysis,
        MelodicPart,
        MixAnalysis,
        Note,
        RhythmAnalysis,
        Segment,
        SoundDesignGuess,
        StemInfo,
        StructureAnalysis,
        TimbreAnalysis,
        TimeSignature,
        TonalAnalysis,
    )

    analysis = TrackAnalysis(
        source_path=data.get("source_path", ""),
        duration=float(data.get("duration", 0.0)),
        sample_rate=int(data.get("sample_rate", 44100)),
        channels=int(data.get("channels", 2)),
        cache_key=data.get("cache_key", ""),
        title=data.get("title", ""),
        artist=data.get("artist", ""),
        metadata=data.get("metadata", {}) or {},
        analysed_at=data.get("analysed_at", ""),
        timings=data.get("timings", {}) or {},
        backends=data.get("backends", {}) or {},
        warnings=list(data.get("warnings", []) or []),
        energy_level=float(data.get("energy_level", 0.5)),
        mood=list(data.get("mood", []) or []),
        genre=[(g["name"], g["probability"]) for g in data.get("genre", []) or []],
    )

    if raw := data.get("rhythm"):
        bpm = raw.get("bpm", {})
        signature = raw.get("time_signature", {})
        analysis.rhythm = RhythmAnalysis(
            bpm=Estimate(
                value=bpm.get("value", 120.0),
                confidence=bpm.get("confidence", 0.5),
                method=bpm.get("method", "cached"),
                notes=bpm.get("notes", ""),
            ),
            beats=np.asarray(raw.get("beats", []), dtype=np.float64),
            downbeats=np.asarray(raw.get("downbeats", []), dtype=np.float64),
            time_signature=TimeSignature(
                signature.get("numerator", 4),
                signature.get("denominator", 4),
                signature.get("confidence", 0.5),
            ),
            grid_offset=raw.get("grid_offset", 0.0),
            is_constant_tempo=raw.get("is_constant_tempo", True),
            tempo_stability=raw.get("tempo_stability", 1.0),
            swing_ratio=raw.get("swing_ratio", 0.5),
            swing_confidence=raw.get("swing_confidence", 0.0),
            groove_deviation_ms=raw.get("groove_deviation_ms", 0.0),
            onset_rate=raw.get("onset_rate", 0.0),
            onsets=np.asarray(raw.get("onsets", []), dtype=np.float64),
        )

    if raw := data.get("tonal"):
        key = raw.get("key", {})
        value = key.get("value", [0, "major"])
        analysis.tonal = TonalAnalysis(
            key=Estimate(
                value=(int(value[0]), str(value[1])) if isinstance(value, list) else (0, "major"),
                confidence=key.get("confidence", 0.5),
                method=key.get("method", "cached"),
                notes=key.get("notes", ""),
            ),
            chords=[
                Chord(
                    time=c["time"], duration=c["duration"], root=c["root"],
                    quality=c["quality"], confidence=c.get("confidence", 0.5),
                    bass=c.get("bass"),
                )
                for c in raw.get("chords", []) or []
            ],
            tuning_hz=raw.get("tuning_hz", 440.0),
            tuning_cents_offset=raw.get("tuning_cents_offset", 0.0),
            scale_conformity=raw.get("scale_conformity", 0.0),
            mode_name=raw.get("mode_name", "unknown"),
            pitch_class_distribution=np.asarray(
                raw.get("pitch_class_distribution", []) or [0.0] * 12
            ),
        )

    if raw := data.get("structure"):
        analysis.structure = StructureAnalysis(
            segments=[
                Segment(
                    start=s["start"], end=s["end"], label=s["label"],
                    confidence=s.get("confidence", 0.5), cluster=s.get("cluster", "A"),
                    start_bar=s.get("start_bar", 1), bar_length=s.get("bar_length", 0),
                    energy=s.get("energy", 0.0), brightness=s.get("brightness", 0.0),
                    active_stems=s.get("active_stems", []) or [],
                )
                for s in raw.get("segments", []) or []
            ],
            form=raw.get("form", ""),
            repetitions=raw.get("repetitions", {}) or {},
            mix_in_points=raw.get("mix_in_points", []) or [],
            mix_out_points=raw.get("mix_out_points", []) or [],
            main_drop_time=raw.get("main_drop_time"),
        )

    if raw := data.get("drums"):
        analysis.drums = DrumAnalysis(
            hits=[
                DrumHit(
                    time=h["time"], kind=h["kind"], velocity=h.get("velocity", 0.8),
                    confidence=h.get("confidence", 0.5),
                    grid_offset_ms=h.get("grid_offset_ms", 0.0),
                )
                for h in raw.get("hits", []) or []
            ],
            patterns=raw.get("patterns", {}) or {},
            groove_name=raw.get("groove_name", "unknown"),
            groove_confidence=raw.get("groove_confidence", 0.0),
            steps_per_bar=raw.get("steps_per_bar", 16),
            humanisation_ms=raw.get("humanisation_ms", {}) or {},
        )

    if raw := data.get("timbre"):
        analysis.timbre = TimbreAnalysis(
            spectral_centroid_hz=raw.get("spectral_centroid_hz", 0.0),
            spectral_bandwidth_hz=raw.get("spectral_bandwidth_hz", 0.0),
            spectral_rolloff_hz=raw.get("spectral_rolloff_hz", 0.0),
            spectral_flatness=raw.get("spectral_flatness", 0.0),
            zero_crossing_rate=raw.get("zero_crossing_rate", 0.0),
            band_balance=raw.get("band_balance", {}) or {},
            descriptors=raw.get("descriptors", []) or [],
            mfcc_mean=np.asarray(raw.get("mfcc_mean", []) or []),
        )

    if raw := data.get("mix"):
        def _effects(items) -> list[EffectGuess]:
            return [
                EffectGuess(
                    name=e["name"], confidence=e.get("confidence", 0.5),
                    parameters=e.get("parameters", {}) or {},
                    evidence=e.get("evidence", ""), order=e.get("order", 0),
                )
                for e in items or []
            ]

        analysis.mix = MixAnalysis(
            loudness=raw.get("loudness", {}) or {},
            stereo_width=raw.get("stereo_width", 0.0),
            phase_correlation=raw.get("phase_correlation", 1.0),
            width_per_band=raw.get("width_per_band", {}) or {},
            spectral_tilt_db_oct=raw.get("spectral_tilt_db_oct", 0.0),
            master_chain=_effects(raw.get("master_chain")),
            stem_chains={k: _effects(v) for k, v in (raw.get("stem_chains") or {}).items()},
            sidechain=raw.get("sidechain", []) or [],
            dc_offset=raw.get("dc_offset", 0.0),
            clipping_samples=raw.get("clipping_samples", 0),
            inferred_bit_depth=raw.get("inferred_bit_depth"),
            lossy_cutoff_hz=raw.get("lossy_cutoff_hz"),
            codec_guess=raw.get("codec_guess"),
        )

    if raw := data.get("lyrics"):
        analysis.lyrics = LyricsAnalysis(
            lines=[
                LyricLine(
                    start=line["start"], end=line["end"], text=line["text"],
                    confidence=line.get("confidence", 0.5), words=line.get("words", []) or [],
                )
                for line in raw.get("lines", []) or []
            ],
            language=raw.get("language", "unknown"),
            language_confidence=raw.get("language_confidence", 0.0),
            is_instrumental=raw.get("is_instrumental", True),
            model=raw.get("model", "cached"),
            hook_candidates=raw.get("hook_candidates", []) or [],
            word_count=raw.get("word_count", 0),
        )

    for name, raw in (data.get("stems") or {}).items():
        analysis.stems[name] = StemInfo(
            name=name, path=raw.get("path"),
            energy_share=raw.get("energy_share", 0.0),
            loudness_lufs=raw.get("loudness_lufs", 0.0),
            peak_dbfs=raw.get("peak_dbfs", 0.0),
            active_regions=[tuple(r) for r in raw.get("active_regions", []) or []],
            freq_low=(raw.get("freq_range") or [20.0, 20000.0])[0],
            freq_high=(raw.get("freq_range") or [20.0, 20000.0])[1],
            stereo_width=raw.get("stereo_width", 0.0),
            method=raw.get("method", "cached"),
        )

    for name, raw in (data.get("parts") or {}).items():
        analysis.parts[name] = MelodicPart(
            name=name,
            notes=[
                Note(
                    start=n["start"], duration=n["duration"], pitch=n["pitch"],
                    velocity=n.get("velocity", 90), confidence=n.get("confidence", 0.5),
                    bend_cents=n.get("bend_cents", 0.0),
                )
                for n in raw.get("notes", []) or []
            ],
            pitch_low=(raw.get("pitch_range") or [0, 127])[0],
            pitch_high=(raw.get("pitch_range") or [0, 127])[1],
            polyphony=raw.get("polyphony", 1.0),
            role=raw.get("role", "unknown"),
            confidence=raw.get("confidence", 0.5),
        )

    for raw in data.get("sound_design", []) or []:
        adsr = raw.get("adsr", {}) or {}
        filt = raw.get("filter", {}) or {}
        analysis.sound_design.append(
            SoundDesignGuess(
                stem=raw.get("stem", ""),
                synthesis_type=raw.get("synthesis_type", "unknown"),
                confidence=raw.get("confidence", 0.3),
                oscillators=raw.get("oscillators", []) or [],
                attack=adsr.get("attack", 0.01), decay=adsr.get("decay", 0.1),
                sustain=adsr.get("sustain", 0.7), release=adsr.get("release", 0.2),
                filter_type=filt.get("type", "lowpass"),
                filter_cutoff_hz=filt.get("cutoff_hz", 20000.0),
                filter_resonance=filt.get("resonance", 0.0),
                filter_envelope=filt.get("envelope", False),
                unison_voices=raw.get("unison_voices", 1),
                detune_cents=raw.get("detune_cents", 0.0),
                recipe=raw.get("recipe", ""),
            )
        )

    return analysis


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------


def analyze_file(
    path: str | Path,
    *,
    settings: Settings | None = None,
    progress: ProgressCallback | None = None,
    use_cache: bool | None = None,
    write_stems: bool = False,
    skip: tuple[str, ...] = (),
) -> TrackAnalysis:
    """One-shot helper used by the CLI, the UI and the tests."""
    pipeline = AnalysisPipeline(settings=settings, progress=progress)
    return pipeline.analyze(path, use_cache=use_cache, write_stems=write_stems, skip=skip)
