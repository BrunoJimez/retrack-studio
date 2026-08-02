"""Ableton Live ``.als`` export.

An ``.als`` is a gzipped XML document. The schema is large, undocumented by
Ableton and version-specific, so this exporter writes the *minimum* well-formed
subset that Live will open: tempo, time signature, MIDI tracks with clips and
notes, track names, colours, mixer values and locators.

What it deliberately does not attempt: device chains. Live's device XML is
version-locked and a malformed device node makes Live refuse the whole file.
Since a wrong-but-loading project is worse than an honest one, the inferred
devices are written into each track's user annotation instead — you see them
in Live's info box, on the right track, and can add the real plugins yourself.

Use the DAWproject exporter when device chains matter; Bitwig and Studio One
read it, and it carries them properly.

*Ableton* and *Live* are trademarks of Ableton AG. This is a clean-room
implementation from community documentation; no Ableton code is used.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from xml.etree import ElementTree as ET

from retrack.logging_setup import get_logger
from retrack.reverse.exporters.midi import _expand_clip_notes
from retrack.reverse.model import Project, Track, TrackKind

log = get_logger(__name__)

#: Live 11 schema revision. Live opens older minor versions and migrates them.
MINOR_VERSION = "11.0_11300"
CREATOR = "Ableton Live 11.3"


def _value(parent: ET.Element, tag: str, value) -> ET.Element:
    if isinstance(value, bool):
        value = "true" if value else "false"
    return ET.SubElement(parent, tag, {"Value": str(value)})


def _colour_index(colour: str) -> int:
    """Map a hex colour onto Live's fixed 70-entry palette, approximately."""
    try:
        value = colour.lstrip("#")
        r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    except (ValueError, IndexError):
        return 0
    # Live's palette is roughly hue-ordered; picking by dominant hue lands
    # close enough that the arrangement stays visually organised.
    if r > g and r > b:
        return 0 if r > 200 else 1
    if g > r and g > b:
        return 17 if g > 200 else 18
    if b > r and b > g:
        return 11 if b > 200 else 12
    return 7


def _mixer(parent: ET.Element, track: Track) -> None:
    mixer = ET.SubElement(parent, "Mixer")
    volume = ET.SubElement(mixer, "Volume")
    manual = 10 ** (track.volume_db / 20.0)
    _value(volume, "Manual", f"{manual:.6f}")
    pan = ET.SubElement(mixer, "Pan")
    _value(pan, "Manual", f"{track.pan:.6f}")
    speaker = ET.SubElement(mixer, "Speaker")
    _value(speaker, "Manual", not track.mute)


def _midi_clip(parent: ET.Element, clip, track: Track, project: Project, clip_id: int) -> None:
    notes = _expand_clip_notes(clip, project)
    if not notes:
        return

    element = ET.SubElement(parent, "MidiClip", {"Id": str(clip_id), "Time": f"{clip.start:.6f}"})
    _value(element, "CurrentStart", f"{clip.start:.6f}")
    _value(element, "CurrentEnd", f"{clip.end:.6f}")

    loop = ET.SubElement(element, "Loop")
    cycle = clip.length
    if clip.loop and clip.notes:
        cycle = max((n.beat + n.length for n in clip.notes), default=clip.length)
        bar = project.beats_per_bar
        cycle = max(bar, round(cycle / bar) * bar) if bar else cycle
    _value(loop, "LoopStart", "0")
    _value(loop, "LoopEnd", f"{cycle:.6f}")
    _value(loop, "StartRelative", "0")
    _value(loop, "LoopOn", clip.loop)
    _value(loop, "OutMarker", f"{clip.length:.6f}")
    _value(loop, "HiddenLoopStart", "0")
    _value(loop, "HiddenLoopEnd", f"{cycle:.6f}")

    _value(element, "Name", clip.name or track.name)
    _value(element, "ColorIndex", _colour_index(clip.colour))
    _value(element, "Disabled", "false")

    notes_element = ET.SubElement(element, "Notes")
    key_tracks = ET.SubElement(notes_element, "KeyTracks")

    by_pitch: dict[int, list] = {}
    for start, length, pitch, velocity in notes:
        by_pitch.setdefault(int(max(0, min(127, pitch))), []).append(
            (start - clip.start, length, velocity)
        )

    for index, (pitch, events) in enumerate(sorted(by_pitch.items())):
        key_track = ET.SubElement(key_tracks, "KeyTrack", {"Id": str(index)})
        container = ET.SubElement(key_track, "Notes")
        for start, length, velocity in sorted(events):
            ET.SubElement(
                container,
                "MidiNoteEvent",
                {
                    "Time": f"{start:.6f}",
                    "Duration": f"{max(length, 0.01):.6f}",
                    "Velocity": f"{max(1, min(127, int(velocity)))}",
                    "OffVelocity": "64",
                    "IsEnabled": "true",
                },
            )
        _value(key_track, "MidiKey", pitch)


def _track(parent: ET.Element, track: Track, project: Project, track_id: int,
           clip_id_start: int) -> int:
    element = ET.SubElement(parent, "MidiTrack", {"Id": str(track_id)})
    _value(element, "LomId", "0")
    _value(element, "IsContentSelectedInDocument", "false")

    name = ET.SubElement(element, "Name")
    _value(name, "EffectiveName", track.name)
    _value(name, "UserName", track.name)

    # Devices could not be written safely, so record them where Live shows them.
    device_text = ""
    if track.devices:
        device_text = "RETRACK inferred chain: " + " -> ".join(
            f"{d.name} ({d.confidence:.0%})" for d in track.devices
        )
    annotation = " | ".join(x for x in (track.annotation, device_text) if x)
    _value(name, "Annotation", annotation[:900])

    _value(element, "Color", _colour_index(track.colour))
    _mixer(element, track)

    device_chain = ET.SubElement(element, "DeviceChain")
    ET.SubElement(device_chain, "Devices")

    main = ET.SubElement(device_chain, "MainSequencer")
    clip_slots = ET.SubElement(main, "ClipTimeable")
    arranger = ET.SubElement(clip_slots, "ArrangerAutomation")
    events = ET.SubElement(arranger, "Events")

    clip_id = clip_id_start
    for clip in track.clips:
        _midi_clip(events, clip, track, project, clip_id)
        clip_id += 1
    return clip_id


def export_ableton(project: Project, path: str | Path, **kwargs) -> Path:
    """Write *project* as an Ableton Live set."""
    path = Path(path).expanduser()
    if path.suffix.lower() != ".als":
        path = path.with_suffix(".als")
    path.parent.mkdir(parents=True, exist_ok=True)

    root = ET.Element(
        "Ableton",
        {
            "MajorVersion": "5",
            "MinorVersion": MINOR_VERSION,
            "SchemaChangeCount": "3",
            "Creator": CREATOR,
            "Revision": "retrack",
        },
    )
    live_set = ET.SubElement(root, "LiveSet")
    _value(live_set, "OverwriteProtectionNumber", "2819")

    tracks_element = ET.SubElement(live_set, "Tracks")
    track_id, clip_id = 8, 1
    for track in project.tracks:
        if track.kind == TrackKind.AUDIO or not track.clips:
            continue
        clip_id = _track(tracks_element, track, project, track_id, clip_id)
        track_id += 1

    master = ET.SubElement(live_set, "MasterTrack")
    master_name = ET.SubElement(master, "Name")
    _value(master_name, "EffectiveName", "Master")
    master_chain_text = " -> ".join(d.name for d in project.master.devices)
    _value(
        master_name,
        "Annotation",
        (f"RETRACK inferred master chain: {master_chain_text}. " if master_chain_text else "")
        + " ".join(project.notes[:2])[:800],
    )
    device_chain = ET.SubElement(master, "DeviceChain")
    ET.SubElement(device_chain, "Devices")
    mixer = ET.SubElement(device_chain, "Mixer")
    tempo = ET.SubElement(mixer, "Tempo")
    _value(tempo, "Manual", f"{project.bpm:.6f}")

    time_signature = ET.SubElement(mixer, "TimeSignature")
    signature_events = ET.SubElement(time_signature, "TimeSignatures")
    ET.SubElement(
        signature_events,
        "RemoteableTimeSignature",
        {
            "Id": "0",
        },
    )
    remoteable = signature_events[0]
    _value(remoteable, "Numerator", project.time_signature[0])
    _value(remoteable, "Denominator", project.time_signature[1])
    _value(remoteable, "Time", "0")

    locators = ET.SubElement(live_set, "Locators")
    inner = ET.SubElement(locators, "Locators")
    for index, marker in enumerate(sorted(project.markers, key=lambda m: m.beat)):
        locator = ET.SubElement(inner, "Locator", {"Id": str(index)})
        _value(locator, "LomId", "0")
        _value(locator, "Time", f"{marker.beat:.6f}")
        _value(locator, "Name", marker.name)
        _value(locator, "Annotation", marker.kind)

    xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    with gzip.open(path, "wb") as handle:
        handle.write(xml)

    log.info(
        "exported Ableton set: %s (%d MIDI tracks; device chains are in the track "
        "annotations — use DAWproject if you need them as real devices)",
        path, track_id - 8,
    )
    return path
