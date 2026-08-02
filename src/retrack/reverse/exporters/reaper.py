"""Reaper ``.rpp`` export.

Reaper's project format is plain text with a simple nested-block syntax, fully
documented and stable across versions. That makes it the easiest DAW format to
write correctly and the easiest for a user to inspect or fix by hand.

MIDI inside an RPP is a run of ``E <delta_ticks> <status> <data1> <data2>``
lines in hexadecimal, with deltas in ticks at the project's PPQ.
"""

from __future__ import annotations

from pathlib import Path

from retrack.logging_setup import get_logger
from retrack.reverse.exporters.midi import _expand_clip_notes
from retrack.reverse.model import Project, Track, TrackKind

log = get_logger(__name__)

PPQ = 960


def _colour_to_reaper(colour: str) -> int:
    """Reaper stores colours as ``0x01BBGGRR``."""
    try:
        value = colour.lstrip("#")
        r, g, b = int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
        return (1 << 24) | (b << 16) | (g << 8) | r
    except (ValueError, IndexError):
        return 0


def _midi_block(track: Track, project: Project, indent: str) -> list[str]:
    """Render every clip on *track* as Reaper MIDI items."""
    lines: list[str] = []
    channel = 9 if track.kind == TrackKind.DRUM else 0
    seconds_per_beat = 60.0 / max(project.bpm, 1e-6)

    for clip in track.clips:
        notes = _expand_clip_notes(clip, project)
        if not notes:
            continue

        position = clip.start * seconds_per_beat
        length = clip.length * seconds_per_beat

        lines.append(f"{indent}<ITEM")
        lines.append(f"{indent}  POSITION {position:.10f}")
        lines.append(f"{indent}  LENGTH {length:.10f}")
        lines.append(f"{indent}  LOOP {1 if clip.loop else 0}")
        lines.append(f"{indent}  NAME \"{clip.name or track.name}\"")
        lines.append(f"{indent}  COLOR {_colour_to_reaper(clip.colour)} B")
        lines.append(f"{indent}  <SOURCE MIDI")
        lines.append(f"{indent}    HASDATA 1 {PPQ} QN")

        # Build (tick, status, pitch, velocity) events relative to the clip.
        events: list[tuple[int, int, int, int]] = []
        for start, note_length, pitch, velocity in notes:
            on = int(round((start - clip.start) * PPQ))
            off = max(on + 1, int(round((start - clip.start + note_length) * PPQ)))
            pitch = max(0, min(127, int(pitch)))
            velocity = max(1, min(127, int(velocity)))
            events.append((on, 0x90 | channel, pitch, velocity))
            events.append((off, 0x80 | channel, pitch, 0))

        # note_off first at equal ticks, so a repeated pitch retriggers cleanly.
        events.sort(key=lambda e: (e[0], 0 if (e[1] & 0xF0) == 0x80 else 1))

        last = 0
        for tick, status, data1, data2 in events:
            delta = max(0, tick - last)
            lines.append(f"{indent}    E {delta} {status:02x} {data1:02x} {data2:02x}")
            last = tick

        end_tick = max(int(round(clip.length * PPQ)), last)
        lines.append(f"{indent}    E {max(0, end_tick - last)} b0 7b 00")
        lines.append(f"{indent}  >")
        lines.append(f"{indent}>")
    return lines


def _audio_block(track: Track, project: Project, indent: str) -> list[str]:
    lines: list[str] = []
    seconds_per_beat = 60.0 / max(project.bpm, 1e-6)
    for clip in track.clips:
        if not clip.audio_path:
            continue
        lines.append(f"{indent}<ITEM")
        lines.append(f"{indent}  POSITION {clip.start * seconds_per_beat:.10f}")
        lines.append(f"{indent}  LENGTH {clip.length * seconds_per_beat:.10f}")
        lines.append(f"{indent}  NAME \"{clip.name or track.name}\"")
        lines.append(f"{indent}  <SOURCE WAVE")
        lines.append(f"{indent}    FILE \"{clip.audio_path}\"")
        lines.append(f"{indent}  >")
        lines.append(f"{indent}>")
    return lines


def export_reaper(project: Project, path: str | Path, **kwargs) -> Path:
    """Write *project* as a Reaper ``.rpp``."""
    path = Path(path).expanduser()
    if path.suffix.lower() != ".rpp":
        path = path.with_suffix(".rpp")
    path.parent.mkdir(parents=True, exist_ok=True)

    from retrack.version import __version__

    lines: list[str] = []
    lines.append(f'<REAPER_PROJECT 0.1 "RETRACK Studio {__version__}" 0')
    lines.append("  RIPPLE 0")
    lines.append("  GROUPOVERRIDE 0 0 0")
    lines.append("  AUTOXFADE 1")
    lines.append(f"  TEMPO {project.bpm:.6f} {project.time_signature[0]} "
                 f"{project.time_signature[1]}")
    lines.append("  PLAYRATE 1 0 0.25 4")
    lines.append("  SAMPLERATE 44100 0 0")

    # Notes as a project-level comment block, so the caveats travel with the file.
    lines.append("  <NOTES 0 2")
    lines.append(f"    |{project.name}")
    lines.append(f"    |Reconstructed by RETRACK Studio {__version__}")
    for note in project.notes[:6]:
        for chunk in _wrap(note, 100):
            lines.append(f"    |{chunk}")
    lines.append("  >")

    # Markers.
    seconds_per_beat = 60.0 / max(project.bpm, 1e-6)
    for index, marker in enumerate(sorted(project.markers, key=lambda m: m.beat), start=1):
        position = marker.beat * seconds_per_beat
        lines.append(
            f'  MARKER {index} {position:.10f} "{marker.name}" 0 '
            f"{_colour_to_reaper(marker.colour)} 1 B"
        )

    # Tracks.
    for track in project.tracks:
        if not track.clips:
            continue
        lines.append("  <TRACK")
        lines.append(f'    NAME "{track.name}"')
        lines.append(f"    PEAKCOL {_colour_to_reaper(track.colour)}")
        volume = 10 ** (track.volume_db / 20.0)
        lines.append(f"    VOLPAN {volume:.6f} {track.pan:.6f} -1 -1 1")
        lines.append(f"    MUTESOLO {1 if track.mute else 0} {1 if track.solo else 0} 0")
        if track.annotation:
            lines.append(f'    TRACKID {{{track.id}}}')

        if track.kind == TrackKind.AUDIO:
            lines.extend(_audio_block(track, project, "    "))
        else:
            lines.extend(_midi_block(track, project, "    "))
        lines.append("  >")

    lines.append(">")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("exported Reaper project: %s (%d tracks)", path, len(project.tracks))
    return path


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    out: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            out.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        out.append(current)
    return out
