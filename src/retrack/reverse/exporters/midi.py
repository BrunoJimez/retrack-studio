"""MIDI export.

Writes a type-1 (multi-track) MIDI file: one track per project track, plus a
tempo/marker track. Drum tracks go to channel 10 with General MIDI note
numbers so they load correctly into any drum instrument.

Loops are expanded on the way out — a DAW importing MIDI expects real notes,
not a loop flag.
"""

from __future__ import annotations

from pathlib import Path

from retrack.logging_setup import get_logger
from retrack.reverse.model import Project, TrackKind

log = get_logger(__name__)

TICKS_PER_BEAT = 960
#: MIDI channel 10 (index 9) is percussion by GM convention.
DRUM_CHANNEL = 9


def _expand_clip_notes(clip, project: Project) -> list[tuple[float, float, int, int]]:
    """``(absolute_beat, length, pitch, velocity)`` with loops unrolled."""
    out: list[tuple[float, float, int, int]] = []
    if not clip.notes:
        return out

    if clip.loop:
        cycle = max((n.beat + n.length for n in clip.notes), default=0.0)
        # Round the cycle up to a whole bar: a one-bar loop whose last note
        # ends early would otherwise be repeated slightly too soon and the
        # pattern would drift out of phase with the grid.
        bar = project.beats_per_bar
        cycle = max(bar, round(cycle / bar) * bar) if bar else cycle
        if cycle <= 0:
            cycle = clip.length
        repeats = max(1, int(round(clip.length / cycle)))
    else:
        cycle, repeats = clip.length, 1

    for repeat in range(repeats):
        offset = clip.start + repeat * cycle
        for note in clip.notes:
            start = offset + note.beat
            if start >= clip.end - 1e-6:
                continue
            length = min(note.length, clip.end - start)
            if length <= 0:
                continue
            out.append((start, length, note.pitch, note.velocity))
    return out


def export_midi(project: Project, path: str | Path, **kwargs) -> Path:
    """Write *project* to a standard MIDI file."""
    try:
        import mido
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "MIDI export needs `mido`. Install it with: pip install mido"
        ) from exc

    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)

    midi = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)

    # ---- conductor track --------------------------------------------------
    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("track_name", name=project.name[:120], time=0))
    conductor.append(
        mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(project.bpm), time=0)
    )
    conductor.append(
        mido.MetaMessage(
            "time_signature",
            numerator=project.time_signature[0],
            denominator=project.time_signature[1],
            time=0,
        )
    )

    events: list[tuple[int, object]] = []
    for marker in sorted(project.markers, key=lambda m: m.beat):
        tick = max(0, int(round(marker.beat * TICKS_PER_BEAT)))
        events.append((tick, mido.MetaMessage("marker", text=marker.name[:120], time=0)))
    last_tick = 0
    for tick, message in sorted(events, key=lambda item: item[0]):
        message.time = tick - last_tick
        conductor.append(message)
        last_tick = tick
    conductor.append(mido.MetaMessage("end_of_track", time=0))
    midi.tracks.append(conductor)

    # ---- one MIDI track per project track ---------------------------------
    channel_pool = [c for c in range(16) if c != DRUM_CHANNEL]
    channel_index = 0

    for track in project.tracks:
        if not track.clips:
            continue

        midi_track = mido.MidiTrack()
        midi_track.append(mido.MetaMessage("track_name", name=track.name[:120], time=0))

        if track.kind == TrackKind.DRUM:
            channel = DRUM_CHANNEL
        else:
            channel = channel_pool[channel_index % len(channel_pool)]
            channel_index += 1

        if track.annotation:
            midi_track.append(mido.MetaMessage("text", text=track.annotation[:120], time=0))

        # Volume and pan as CC, so the balance survives the round trip.
        volume = int(max(0, min(127, round(100 * (10 ** (track.volume_db / 20.0))))))
        midi_track.append(
            mido.Message("control_change", channel=channel, control=7, value=volume, time=0)
        )
        pan = int(max(0, min(127, round(64 + track.pan * 63))))
        midi_track.append(
            mido.Message("control_change", channel=channel, control=10, value=pan, time=0)
        )

        raw: list[tuple[int, object]] = []
        for clip in track.clips:
            for start, length, pitch, velocity in _expand_clip_notes(clip, project):
                on_tick = max(0, int(round(start * TICKS_PER_BEAT)))
                off_tick = max(on_tick + 1, int(round((start + length) * TICKS_PER_BEAT)))
                pitch = int(max(0, min(127, pitch)))
                velocity = int(max(1, min(127, velocity)))
                raw.append(
                    (on_tick, mido.Message("note_on", channel=channel, note=pitch,
                                           velocity=velocity, time=0))
                )
                raw.append(
                    (off_tick, mido.Message("note_off", channel=channel, note=pitch,
                                            velocity=0, time=0))
                )

        # Sort by tick, with note_off before note_on at the same tick so a
        # repeated pitch retriggers instead of being cut short.
        raw.sort(key=lambda item: (item[0], 0 if item[1].type == "note_off" else 1))

        last_tick = 0
        for tick, message in raw:
            message.time = max(0, tick - last_tick)
            midi_track.append(message)
            last_tick = tick

        midi_track.append(mido.MetaMessage("end_of_track", time=0))
        midi.tracks.append(midi_track)

    midi.save(str(path))
    note_count = sum(t.note_count for t in project.tracks)
    log.info("exported MIDI: %s (%d tracks, %d notes)", path, len(midi.tracks) - 1, note_count)
    return path


def export_stem_midi(project: Project, directory: str | Path) -> list[Path]:
    """One MIDI file per track — handy for dragging individual parts into a DAW."""
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for track in project.tracks:
        if not track.clips or track.note_count == 0:
            continue
        single = Project(
            name=f"{project.name} — {track.name}",
            bpm=project.bpm,
            time_signature=project.time_signature,
            key_root=project.key_root,
            key_mode=project.key_mode,
            grid_offset_s=project.grid_offset_s,
            length_beats=project.length_beats,
        )
        single.tracks = [track]
        safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in track.name).strip()
        written.append(export_midi(single, directory / f"{safe or 'track'}.mid"))
    return written
