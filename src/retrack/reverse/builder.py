"""Turning an analysis into an editable project.

This is where measurement becomes reconstruction. The analysis says "there are
kick hits at these 288 times"; the builder says "there is a drum track with a
kick lane, whose clip in bars 17-32 loops this one-bar pattern".

Two ideas do most of the work:

**Clips follow the arrangement.** Material is cut at section boundaries, not
dumped into one long clip, because that is how the track was actually built
and how anyone editing it will want to work.

**Repetition becomes loops.** When the same bar repeats through a section, one
clip is emitted with ``loop=True`` rather than sixteen copies. That is both
smaller and more truthful about how the original was made.
"""

from __future__ import annotations

import numpy as np

from retrack.analysis.features import (
    DRUM_GM_NOTES,
    EffectGuess,
    Segment,
    SoundDesignGuess,
    TrackAnalysis,
)
from retrack.logging_setup import get_logger
from retrack.reverse.model import (
    ROLE_COLOURS,
    AutomationLane,
    AutomationPoint,
    Clip,
    ClipNote,
    Device,
    Project,
    Track,
    TrackKind,
)

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Devices from effect guesses
# ---------------------------------------------------------------------------

_EFFECT_TO_DEVICE = {
    "reverb": ("Reverb", "reverb"),
    "delay": ("Delay", "delay"),
    "saturation/limiting": ("Saturator", "saturation"),
    "high-pass filter": ("EQ (high-pass)", "eq"),
    "mastering loudness": ("Limiter", "limiter"),
    "stereo width / bass mono": ("Stereo Imager", "imager"),
    "phase warning": ("Phase check", "utility"),
}


def device_from_effect(guess: EffectGuess) -> Device:
    name, kind = _EFFECT_TO_DEVICE.get(guess.name, (guess.name.title(), "effect"))
    return Device(
        name=name,
        kind=kind,
        parameters=dict(guess.parameters),
        confidence=guess.confidence,
        evidence=guess.evidence,
    )


def instrument_from_sound_design(guess: SoundDesignGuess) -> Device:
    """A synth device carrying the reconstructed patch."""
    return Device(
        name=f"Synth ({guess.synthesis_type})",
        kind="instrument",
        parameters={
            "synthesis": guess.synthesis_type,
            "attack": round(guess.attack, 4),
            "decay": round(guess.decay, 4),
            "sustain": round(guess.sustain, 3),
            "release": round(guess.release, 4),
            "filter_type": guess.filter_type,
            "filter_cutoff_hz": round(guess.filter_cutoff_hz, 1),
            "filter_resonance": round(guess.filter_resonance, 3),
            "filter_envelope": guess.filter_envelope,
            "unison_voices": guess.unison_voices,
            "detune_cents": round(guess.detune_cents, 1),
            "recipe": guess.recipe,
        },
        confidence=guess.confidence,
        evidence="reconstructed from the isolated stem's spectrum and envelope",
    )


# ---------------------------------------------------------------------------
# Clip slicing
# ---------------------------------------------------------------------------


def _segment_bounds_beats(
    segments: list[Segment], project: Project, analysis: TrackAnalysis
) -> list[tuple[float, float, str]]:
    """Section boundaries in beats: ``[(start, end, label), ...]``."""
    if not segments:
        return [(0.0, project.length_beats, "full")]
    bounds = []
    for segment in segments:
        start = project.seconds_to_beats(segment.start)
        end = project.seconds_to_beats(segment.end)
        if end - start > 0.5:
            bounds.append((start, end, segment.label))
    return bounds or [(0.0, project.length_beats, "full")]


def _notes_to_clips(
    notes: list[tuple[float, float, int, int, float]],
    bounds: list[tuple[float, float, str]],
    *,
    beats_per_bar: int,
    detect_loops: bool = True,
) -> list[Clip]:
    """Cut ``(start_beat, length_beats, pitch, velocity, confidence)`` into clips."""
    clips: list[Clip] = []
    for start, end, label in bounds:
        inside = [n for n in notes if start - 1e-6 <= n[0] < end - 1e-6]
        if not inside:
            continue
        clip = Clip(
            start=start,
            length=end - start,
            name=label,
            segment_label=label,
            notes=[
                ClipNote(
                    beat=n[0] - start,
                    length=n[1],
                    pitch=n[2],
                    velocity=n[3],
                    confidence=n[4],
                )
                for n in inside
            ],
        )
        if detect_loops:
            _mark_loop(clip, beats_per_bar)
        clips.append(clip)
    return clips


def _mark_loop(clip: Clip, beats_per_bar: int) -> None:
    """Detect a repeating bar pattern and shorten the clip to one cycle.

    Tries loop lengths of 1, 2 and 4 bars, longest first: a 4-bar phrase that
    happens to repeat every bar should still be described as 4 bars if that is
    what actually repeats.
    """
    if not clip.notes or clip.length < beats_per_bar * 2:
        return

    for bars in (4, 2, 1):
        cycle = bars * beats_per_bar
        if clip.length < cycle * 2 - 1e-6:
            continue
        repeats = int(round(clip.length / cycle))
        if repeats < 2:
            continue

        # Fold every cycle onto the first and check they agree.
        reference = sorted(
            (round(n.beat % cycle, 3), n.pitch) for n in clip.notes if n.beat < cycle
        )
        if not reference:
            continue
        matches = True
        for r in range(1, repeats):
            window = sorted(
                (round(n.beat % cycle, 3), n.pitch)
                for n in clip.notes
                if cycle * r <= n.beat < cycle * (r + 1)
            )
            if window != reference:
                matches = False
                break
        if matches:
            clip.notes = [n for n in clip.notes if n.beat < cycle]
            clip.loop = True
            clip.name = f"{clip.name} (loop {bars} bar{'s' if bars > 1 else ''})"
            return


# ---------------------------------------------------------------------------
# Automation
# ---------------------------------------------------------------------------


def _filter_automation(
    analysis: TrackAnalysis, project: Project, stem_audio: np.ndarray | None, sr: int
) -> AutomationLane | None:
    """Recover a filter-cutoff automation curve from the stem's brightness.

    A rising spectral centroid through a build-up is almost always a filter
    opening. Tracking it gives back one of the most characteristic gestures in
    electronic music as an editable curve.
    """
    if stem_audio is None or stem_audio.size < sr:
        return None
    try:
        import librosa

        hop = 2048
        spec = np.abs(librosa.stft(stem_audio, n_fft=4096, hop_length=hop))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
        total = np.maximum(spec.sum(axis=0), 1e-9)
        cumulative = np.cumsum(spec, axis=0) / total
        # The 90th-percentile frequency tracks a low-pass cutoff closely.
        indices = np.argmax(cumulative >= 0.90, axis=0)
        cutoff = freqs[np.clip(indices, 0, freqs.size - 1)]
    except Exception as exc:
        log.debug("filter automation extraction failed: %s", exc)
        return None

    if cutoff.size < 8:
        return None

    from retrack.audio.dsp import smooth

    cutoff = smooth(cutoff.astype(np.float32), 9)
    # Only worth recording if it actually moves.
    spread = float(np.percentile(cutoff, 95) / max(np.percentile(cutoff, 5), 1e-6))
    if spread < 1.8:
        return None

    times = np.arange(cutoff.size) * hop / sr
    # Thin the curve: one point every half bar is plenty and keeps the export
    # readable in a DAW.
    step = max(1, int(round((project.beats_per_bar / 2) * 60.0 / project.bpm * sr / hop)))
    points = [
        AutomationPoint(
            beat=project.seconds_to_beats(float(times[i])),
            value=float(cutoff[i]),
        )
        for i in range(0, cutoff.size, step)
    ]
    if len(points) < 4:
        return None

    return AutomationLane(
        target="filter.cutoff",
        points=points,
        unit="hz",
        confidence=float(np.clip((spread - 1.8) / 6.0 + 0.35, 0.2, 0.85)),
    )


def _volume_automation(
    segments: list[Segment], project: Project
) -> AutomationLane | None:
    """Section-level volume moves, from the per-section energy."""
    if len(segments) < 3:
        return None
    energies = np.array([s.energy for s in segments])
    if float(energies.max() - energies.min()) < 0.15:
        return None
    peak = max(float(energies.max()), 1e-6)
    points = []
    for segment in segments:
        beat = project.seconds_to_beats(segment.start)
        db = 20.0 * np.log10(max(segment.energy / peak, 1e-3))
        points.append(AutomationPoint(beat=beat, value=float(np.clip(db, -40.0, 0.0)), curve="hold"))
    return AutomationLane(target="volume", points=points, unit="db", confidence=0.5)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_project(
    analysis: TrackAnalysis,
    *,
    stems: dict[str, np.ndarray] | None = None,
    sr: int = 44100,
    separate_drum_lanes: bool = True,
    detect_loops: bool = True,
    include_audio_tracks: bool = False,
) -> Project:
    """Reconstruct a :class:`Project` from a completed analysis."""
    rhythm = analysis.rhythm
    bpm = rhythm.bpm.value if rhythm else 120.0
    beats_per_bar = rhythm.time_signature.beats_per_bar if rhythm else 4
    grid_offset = rhythm.grid_offset if rhythm else 0.0

    project = Project(
        name=analysis.display_name,
        bpm=float(bpm),
        time_signature=(
            (rhythm.time_signature.numerator, rhythm.time_signature.denominator)
            if rhythm
            else (4, 4)
        ),
        key_root=analysis.tonal.key_root if analysis.tonal else 0,
        key_mode=analysis.tonal.key_mode if analysis.tonal else "major",
        grid_offset_s=grid_offset,
        source_audio=analysis.source_path,
    )
    project.length_beats = project.seconds_to_beats(analysis.duration)

    segments = analysis.structure.segments if analysis.structure else []
    bounds = _segment_bounds_beats(segments, project, analysis)

    # ---- markers ----------------------------------------------------------
    for segment in segments:
        project.add_marker(
            project.seconds_to_beats(segment.start),
            f"{segment.label} ({segment.cluster})",
            "section",
        )
    if analysis.structure:
        if analysis.structure.main_drop_time is not None:
            project.add_marker(
                project.seconds_to_beats(analysis.structure.main_drop_time), "MAIN DROP", "drop"
            )
        for t in analysis.structure.mix_in_points[:4]:
            project.add_marker(project.seconds_to_beats(t), "mix in", "mix_in")
        for t in analysis.structure.mix_out_points[:4]:
            project.add_marker(project.seconds_to_beats(t), "mix out", "mix_out")

    # ---- drum tracks ------------------------------------------------------
    if analysis.drums and analysis.drums.hits:
        drums = analysis.drums
        by_kind: dict[str, list] = {}
        for hit in drums.hits:
            by_kind.setdefault(hit.kind, []).append(hit)

        if separate_drum_lanes:
            # One track per drum class. This is how a producer works — you
            # want to mute just the hats — and it makes the arrangement view
            # legible in a way a single lane never is.
            for kind, hits in sorted(by_kind.items(), key=lambda kv: -len(kv[1])):
                if len(hits) < 4:
                    continue
                notes = [
                    (
                        project.seconds_to_beats(h.time),
                        0.25,
                        DRUM_GM_NOTES.get(kind, 63),
                        int(np.clip(h.velocity * 127, 1, 127)),
                        h.confidence,
                    )
                    for h in hits
                ]
                clips = _notes_to_clips(
                    notes, bounds, beats_per_bar=beats_per_bar, detect_loops=detect_loops
                )
                if not clips:
                    continue
                humanisation = drums.humanisation_ms.get(kind, 0.0)
                track = Track(
                    name=kind.replace("_", " ").title(),
                    kind=TrackKind.DRUM,
                    clips=clips,
                    drum_kind=kind,
                    source_stem="drums",
                    confidence=float(np.mean([h.confidence for h in hits])),
                    annotation=(
                        f"{len(hits)} hits, timing deviation {humanisation:.1f} ms "
                        + ("(quantised)" if humanisation < 8 else "(played / humanised)")
                    ),
                )
                project.add_track(track)
        else:
            notes = [
                (
                    project.seconds_to_beats(h.time),
                    0.25,
                    DRUM_GM_NOTES.get(h.kind, 63),
                    int(np.clip(h.velocity * 127, 1, 127)),
                    h.confidence,
                )
                for h in drums.hits
            ]
            clips = _notes_to_clips(
                notes, bounds, beats_per_bar=beats_per_bar, detect_loops=detect_loops
            )
            project.add_track(
                Track(
                    name="Drums",
                    kind=TrackKind.DRUM,
                    clips=clips,
                    source_stem="drums",
                    annotation=f"groove: {drums.groove_name}",
                )
            )

    # ---- melodic tracks ---------------------------------------------------
    for stem_name, part in analysis.parts.items():
        if not part.notes:
            continue
        notes = [
            (
                project.seconds_to_beats(n.start),
                max(n.duration * bpm / 60.0, 0.05),
                n.pitch,
                n.velocity,
                n.confidence,
            )
            for n in part.notes
        ]
        clips = _notes_to_clips(
            notes, bounds, beats_per_bar=beats_per_bar, detect_loops=detect_loops
        )
        if not clips:
            continue

        stem_info = analysis.stems.get(stem_name)
        # Name from the role, but keep the stem when several parts share a
        # role — three tracks all called "Stab" is useless in an arrangement
        # view and ambiguous in every exported format.
        role_count = sum(1 for p in analysis.parts.values() if p.role == part.role)
        if part.role == "unknown":
            track_name = stem_name.title()
        elif role_count > 1:
            track_name = f"{part.role.title()} ({stem_name})"
        else:
            track_name = part.role.title()

        track = Track(
            name=track_name,
            kind=TrackKind.MIDI,
            clips=clips,
            source_stem=stem_name,
            volume_db=0.0,
            confidence=part.confidence,
            colour=ROLE_COLOURS.get(part.role, ROLE_COLOURS.get(stem_name, "#5a7fa8")),
            annotation=(
                f"{len(part.notes)} notes, range "
                f"{part.pitch_low}-{part.pitch_high}, polyphony {part.polyphony:.1f}"
                + (f", {stem_info.loudness_lufs:.1f} LUFS" if stem_info else "")
            ),
        )

        # Instrument from the sound-design reconstruction.
        design = next((s for s in analysis.sound_design if s.stem == stem_name), None)
        if design:
            track.devices.append(instrument_from_sound_design(design))

        # Effects inferred for this stem.
        if analysis.mix:
            for guess in analysis.mix.stem_chains.get(stem_name, []):
                track.devices.append(device_from_effect(guess))

        # Automation from the stem audio.
        if stems and stem_name in stems:
            data = stems[stem_name]
            mono = data.mean(axis=0) if data.ndim == 2 else data
            lane = _filter_automation(analysis, project, mono, sr)
            if lane:
                track.automation.append(lane)

        # Sidechain, expressed as a device so it is visible and editable.
        if analysis.mix:
            for link in analysis.mix.sidechain:
                if link.get("target") == stem_name:
                    track.devices.append(
                        Device(
                            name="Sidechain compressor",
                            kind="compressor",
                            parameters={
                                "source": link.get("source", "kick"),
                                "depth_db": link.get("depth_db", 0.0),
                                "attack_ms": link.get("attack_ms", 0.0),
                                "release_ms": link.get("release_ms", 0.0),
                            },
                            confidence=link.get("confidence", 0.5),
                            evidence=(
                                f"stem level dips {link.get('depth_db', 0):.1f} dB after every "
                                f"{link.get('source', 'kick')} and recovers over "
                                f"{link.get('release_ms', 0):.0f} ms"
                            ),
                        )
                    )

        project.add_track(track)

    # ---- audio reference tracks ------------------------------------------
    if include_audio_tracks:
        for stem_name, info in analysis.stems.items():
            if not info.path:
                continue
            project.add_track(
                Track(
                    name=f"{stem_name.title()} (audio)",
                    kind=TrackKind.AUDIO,
                    source_stem=stem_name,
                    clips=[
                        Clip(
                            start=0.0,
                            length=project.length_beats,
                            name=stem_name,
                            audio_path=info.path,
                        )
                    ],
                    annotation="rendered stem, for reference against the MIDI reconstruction",
                )
            )

    # ---- master chain -----------------------------------------------------
    if analysis.mix:
        for guess in analysis.mix.master_chain:
            project.master.devices.append(device_from_effect(guess))
        lane = _volume_automation(segments, project)
        if lane:
            project.master.automation.append(lane)

    # ---- return tracks ----------------------------------------------------
    # A reverb return is how these effects are actually wired in practice, and
    # putting one in the project makes the send amounts visible.
    reverb_users = [
        name
        for name, chain in (analysis.mix.stem_chains.items() if analysis.mix else [])
        if any(d.name == "reverb" for d in chain)
    ]
    if reverb_users:
        reverb_guess = next(
            (
                d
                for name in reverb_users
                for d in analysis.mix.stem_chains[name]
                if d.name == "reverb"
            ),
            None,
        )
        return_track = Track(
            name="Return A — Reverb",
            kind=TrackKind.RETURN,
            colour="#6ad0c0",
            devices=[device_from_effect(reverb_guess)] if reverb_guess else [],
            annotation="shared reverb bus inferred from decay tails on several stems",
        )
        project.returns.append(return_track)
        for track in project.tracks:
            if track.source_stem in reverb_users:
                track.sends["Return A — Reverb"] = 0.3

    # ---- confidence -------------------------------------------------------
    confidences = [t.confidence for t in project.tracks if t.confidence > 0]
    base = float(np.mean(confidences)) if confidences else 0.3
    grid_confidence = rhythm.bpm.confidence if rhythm else 0.3
    project.confidence = float(np.clip(0.55 * grid_confidence + 0.45 * base, 0.05, 0.95))

    project.notes = _build_notes(analysis, project)

    log.info(
        "project rebuilt: %d tracks, %d clips, %d notes, confidence %.2f",
        len(project.tracks),
        sum(len(t.clips) for t in project.tracks),
        sum(t.note_count for t in project.tracks),
        project.confidence,
    )
    return project


def _build_notes(analysis: TrackAnalysis, project: Project) -> list[str]:
    """Caveats the user should read before trusting the reconstruction."""
    notes = [
        "This project was inferred from rendered audio. It reproduces what can be "
        "measured, not the original session — instrument choices, exact plugin "
        "settings and the producer's routing cannot be recovered from a mixdown.",
    ]
    if analysis.backends.get("separation", "").startswith("spectral"):
        notes.append(
            "Stems came from the built-in spectral separator. Install the [ai] extra "
            "for Demucs and re-run: note transcription and drum classification "
            "improve substantially with cleaner stems."
        )
    if analysis.rhythm and not analysis.rhythm.is_constant_tempo:
        notes.append(
            "The tempo is not constant, so the bar grid drifts relative to the audio. "
            "Bar numbers late in the track are approximate."
        )
    if analysis.mix and analysis.mix.codec_guess:
        notes.append(
            f"The source appears to be lossy ({analysis.mix.codec_guess}). "
            "High-frequency content above the codec's cutoff is missing from the "
            "analysis and from any stem rendered here."
        )
    for warning in analysis.warnings:
        notes.append(warning)
    return notes
