"""Audio to MIDI: recovering the notes that were played.

Backends
--------
* **Spotify Basic Pitch** (Apache-2.0) when installed. Small, polyphonic,
  instrument-agnostic, runs fine on CPU. This is the recommended path.
* **RETRACK's built-in CQT note tracker** otherwise. Harmonic-sum salience over
  a constant-Q spectrum, peak tracking with hysteresis, then note segmentation.
  It leans monophonic and will miss inner voices of dense chords, but it
  recovers basslines, leads and arpeggios — which is most of what matters for
  reverse-engineering electronic music — with no dependencies.

Both paths end at the same place: a list of :class:`Note`, snapped to the bar
grid, ready for the piano roll, the MIDI exporter and the learn-mode highway.
"""

from __future__ import annotations

import numpy as np

from retrack.analysis.features import MelodicPart, Note
from retrack.logging_setup import get_logger
from retrack.system import deps

log = get_logger(__name__)

HOP = 512
#: Analysis range. A2 (110 Hz) up to C7 — below that is sub-bass with no
#: recoverable pitch, above it is almost always a harmonic of something else.
MIDI_MIN = 33
MIDI_MAX = 96


# ---------------------------------------------------------------------------
# Basic Pitch
# ---------------------------------------------------------------------------


def transcribe_basic_pitch(
    y: np.ndarray,
    sr: int,
    *,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_ms: float = 58.0,
) -> list[Note]:
    """Run Basic Pitch. Returns notes sorted by start time."""
    deps.require("basic_pitch")
    from basic_pitch.inference import predict

    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH

        model = str(ICASSP_2022_MODEL_PATH)
    except Exception:
        model = None

    import tempfile
    from pathlib import Path

    from retrack.audio.io import AudioBuffer, save_audio

    # Basic Pitch's public API takes a path, so stage the audio.
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "input.wav"
        save_audio(AudioBuffer(y[np.newaxis, :], sr), staged)
        kwargs = {
            "onset_threshold": onset_threshold,
            "frame_threshold": frame_threshold,
            "minimum_note_length": min_note_ms,
        }
        if model:
            kwargs["model_or_model_path"] = model
        _, _, note_events = predict(str(staged), **kwargs)

    notes = [
        Note(
            start=float(start),
            duration=max(float(end - start), 0.01),
            pitch=int(pitch),
            velocity=int(np.clip(amplitude * 127, 1, 127)),
            confidence=float(np.clip(amplitude, 0.0, 1.0)),
        )
        for start, end, pitch, amplitude, *_ in note_events
    ]
    notes.sort(key=lambda n: (n.start, n.pitch))
    log.info("basic-pitch: %d notes", len(notes))
    return notes


# ---------------------------------------------------------------------------
# Built-in CQT tracker
# ---------------------------------------------------------------------------


def _harmonic_salience(cqt: np.ndarray, bins_per_octave: int, n_harmonics: int = 5) -> np.ndarray:
    """Sum each pitch bin with its harmonics.

    A single note produces energy at f, 2f, 3f... Adding those back onto the
    fundamental's bin makes the true pitch stand out and, importantly,
    suppresses the octave error where the first harmonic is mistaken for a
    separate note.
    """
    salience = cqt.copy()
    for harmonic in range(2, n_harmonics + 1):
        offset = int(round(bins_per_octave * np.log2(harmonic)))
        if offset >= cqt.shape[0]:
            break
        weight = 1.0 / harmonic
        salience[: cqt.shape[0] - offset] += weight * cqt[offset:]
    return salience


def transcribe_builtin(
    y: np.ndarray,
    sr: int,
    *,
    max_polyphony: int = 4,
    threshold_ratio: float = 0.18,
    min_note_ms: float = 60.0,
) -> list[Note]:
    """CQT salience note tracker with no external model."""
    import librosa

    bins_per_octave = 12
    n_bins = MIDI_MAX - MIDI_MIN

    try:
        cqt = np.abs(
            librosa.cqt(
                y,
                sr=sr,
                hop_length=HOP,
                fmin=librosa.midi_to_hz(MIDI_MIN),
                n_bins=n_bins,
                bins_per_octave=bins_per_octave,
            )
        )
    except Exception as exc:
        log.warning("CQT failed (%s); no notes transcribed", exc)
        return []

    salience = _harmonic_salience(cqt, bins_per_octave)

    # Per-frame adaptive threshold: quiet passages should still yield notes.
    frame_peak = salience.max(axis=0, keepdims=True)
    normalised = salience / np.maximum(frame_peak, 1e-9)
    active = normalised > threshold_ratio

    # A purely per-frame threshold has no notion of silence: it normalises
    # each frame by its own peak, so the noise floor of an empty stem gets
    # promoted to "notes" exactly as readily as a real melody. On a stem the
    # separator left nearly empty this produces thousands of phantom notes.
    # Gate on an absolute level as well, referenced to the loudest material in
    # the track.
    global_reference = float(np.percentile(salience, 99.5))
    if global_reference <= 1e-9:
        return []
    active &= salience > global_reference * 0.05

    # Keep only the strongest `max_polyphony` bins per frame.
    if max_polyphony < n_bins:
        ranked = np.argsort(-salience, axis=0)[:max_polyphony]
        keep = np.zeros_like(active)
        for frame in range(salience.shape[1]):
            keep[ranked[:, frame], frame] = True
        active &= keep

    # Hysteresis: once a note is on, hold it with a lower threshold so vibrato
    # and amplitude dips do not chop it into fragments.
    hold = normalised > threshold_ratio * 0.55
    for frame in range(1, active.shape[1]):
        active[:, frame] |= active[:, frame - 1] & hold[:, frame]

    frame_duration = HOP / sr
    min_frames = max(1, int(min_note_ms / 1000.0 / frame_duration))

    notes: list[Note] = []
    for bin_index in range(n_bins):
        row = active[bin_index]
        if not row.any():
            continue
        start: int | None = None
        for frame in range(row.size + 1):
            on = bool(row[frame]) if frame < row.size else False
            if on and start is None:
                start = frame
            elif not on and start is not None:
                length = frame - start
                if length >= min_frames:
                    level = float(salience[bin_index, start:frame].mean())
                    peak = float(salience[bin_index].max()) or 1.0
                    notes.append(
                        Note(
                            start=start * frame_duration,
                            duration=length * frame_duration,
                            pitch=MIDI_MIN + bin_index,
                            velocity=int(np.clip(40 + level / peak * 80, 1, 127)),
                            confidence=float(np.clip(level / peak, 0.05, 0.95)),
                        )
                    )
                start = None

    notes.sort(key=lambda n: (n.start, n.pitch))

    # Sanity cap. Real parts do not exceed a few notes per second; anything
    # beyond that is the tracker fragmenting noise, and passing it downstream
    # would corrupt the ADSR estimate, bloat the project file and make the
    # piano roll unreadable. Keep the most confident notes and say so.
    duration = y.size / sr
    limit = int(max(32, duration * 14))
    if len(notes) > limit:
        log.info(
            "CQT tracker produced %d notes over %.0f s (%.1f/s); keeping the %d most "
            "confident — the source is probably noise rather than a melodic part",
            len(notes), duration, len(notes) / max(duration, 1e-6), limit,
        )
        notes = sorted(notes, key=lambda n: -n.confidence)[:limit]
        notes.sort(key=lambda n: (n.start, n.pitch))

    log.info("built-in CQT tracker: %d notes", len(notes))
    return notes


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def remove_harmonic_ghosts(notes: list[Note], tolerance: float = 0.06) -> list[Note]:
    """Drop notes that are just the octave/fifth of a louder simultaneous note.

    The CQT tracker in particular will report the octave above a strong bass
    note as its own event. A real octave doubling exists in music, but it
    almost always starts *with* the lower note and has comparable level; a
    ghost is quieter and starts fractionally later.
    """
    if len(notes) < 2:
        return notes

    kept: list[Note] = []
    for note in notes:
        ghost = False
        for other in notes:
            if other is note or other.velocity <= note.velocity:
                continue
            interval = note.pitch - other.pitch
            if interval not in (12, 19, 24, 7):
                continue
            # Overlapping in time and starting at roughly the same moment?
            if abs(note.start - other.start) > tolerance:
                continue
            if note.start >= other.end:
                continue
            if note.velocity < other.velocity * 0.62:
                ghost = True
                break
        if not ghost:
            kept.append(note)
    if len(kept) < len(notes):
        log.debug("removed %d harmonic ghost notes", len(notes) - len(kept))
    return kept


def quantize_notes(
    notes: list[Note],
    beats: np.ndarray,
    *,
    division: float = 0.25,
    strength: float = 1.0,
) -> list[Note]:
    """Snap note starts and lengths to the grid.

    *strength* of 1.0 fully quantises; 0.0 leaves the performance untouched.
    Partial values preserve the original feel while tidying the grid, which is
    what you want before exporting to a DAW.
    """
    if beats.size < 2 or not notes:
        return notes
    period = float(np.median(np.diff(beats)))
    step = period * division
    if step <= 0:
        return notes
    origin = float(beats[0])

    for note in notes:
        target_start = origin + round((note.start - origin) / step) * step
        note.start += (target_start - note.start) * strength
        steps = max(1, round(note.duration / step))
        target_duration = steps * step
        note.duration += (target_duration - note.duration) * strength
    return notes


def infer_role(notes: list[Note], bar_duration: float) -> tuple[str, float]:
    """Classify what musical role a part plays."""
    if not notes:
        return "unknown", 0.0

    pitches = np.array([n.pitch for n in notes])
    durations = np.array([n.duration for n in notes])
    starts = np.array([n.start for n in notes])

    mean_pitch = float(pitches.mean())
    mean_duration = float(np.median(durations))
    note_rate = len(notes) / max(starts.max() - starts.min(), 1e-6)

    # Polyphony: average number of notes sounding at once.
    overlaps = 0
    for note in notes:
        overlaps += sum(
            1 for other in notes if other is not note and other.start < note.end <= other.end
        )
    polyphony = 1.0 + overlaps / max(len(notes), 1)

    if mean_pitch < 52 and polyphony < 1.6:
        return "bassline", 0.8
    if polyphony >= 2.2 and mean_duration > bar_duration * 0.2:
        return "pad" if mean_duration > bar_duration * 0.6 else "chords", 0.75
    if polyphony >= 2.0:
        return "stab", 0.6
    if note_rate > 6.0 and mean_duration < bar_duration * 0.1:
        return "arpeggio", 0.7
    if mean_pitch > 70:
        return "lead", 0.65
    return "melody", 0.5


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def transcribe(
    y: np.ndarray,
    sr: int,
    *,
    name: str = "part",
    backend: str = "auto",
    beats: np.ndarray | None = None,
    bar_duration: float = 2.0,
    quantize: bool = True,
    quantize_strength: float = 0.85,
    max_polyphony: int = 4,
) -> tuple[MelodicPart, str]:
    """Transcribe a melodic stem. Returns ``(part, backend_used)``."""
    if y.size == 0 or float(np.max(np.abs(y))) < 1e-5:
        return MelodicPart(name=name), "silent"

    use_basic_pitch = backend in ("auto", "basic_pitch") and deps.has("basic_pitch")
    if backend == "basic_pitch" and not use_basic_pitch:
        log.warning("basic-pitch requested but unavailable; using the built-in tracker")

    notes: list[Note] = []
    used = "retrack_cqt"
    if use_basic_pitch:
        try:
            notes = transcribe_basic_pitch(y, sr)
            used = "basic_pitch"
        except Exception as exc:
            log.warning("basic-pitch failed (%s); using the built-in tracker", exc)
            notes = []

    if not notes:
        notes = transcribe_builtin(y, sr, max_polyphony=max_polyphony)
        used = "retrack_cqt"

    notes = remove_harmonic_ghosts(notes)
    if quantize and beats is not None and beats.size >= 2:
        notes = quantize_notes(notes, beats, strength=quantize_strength)

    role, role_confidence = infer_role(notes, bar_duration)

    pitches = [n.pitch for n in notes]
    overlaps = 0
    for note in notes:
        overlaps += sum(
            1 for other in notes if other is not note and other.start < note.end <= other.end
        )

    part = MelodicPart(
        name=name,
        notes=notes,
        pitch_low=min(pitches) if pitches else 0,
        pitch_high=max(pitches) if pitches else 127,
        polyphony=1.0 + overlaps / max(len(notes), 1),
        role=role,
        confidence=role_confidence,
    )
    log.info(
        "transcribed '%s' (%s): %d notes, role=%s, range %d-%d",
        name, used, len(notes), role, part.pitch_low, part.pitch_high,
    )
    return part, used
