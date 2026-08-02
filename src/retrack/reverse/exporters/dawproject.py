"""DAWproject export — the preferred format.

DAWproject is an open, MIT-licensed session-exchange standard published by
Bitwig. A ``.dawproject`` is a ZIP containing ``project.xml`` (structure,
clips, notes, automation, devices), ``metadata.xml`` and any referenced media.

It is the right default here because it is the only open format that carries
*device chains* alongside the notes — meaning the reconstructed synth patches,
the sidechain compressor and the master chain survive the export instead of
being silently dropped, which is what happens with MIDI.

Reference: https://github.com/bitwig/dawproject
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from retrack.logging_setup import get_logger
from retrack.reverse.model import Project, Track, TrackKind

log = get_logger(__name__)

DAWPROJECT_VERSION = "1.0"


def _indent(element: ET.Element, level: int = 0) -> None:
    """Pretty-print in place — the files are meant to be readable."""
    pad = "\n" + "  " * level
    if len(element):
        if not (element.text or "").strip():
            element.text = pad + "  "
        for child in element:
            _indent(child, level + 1)
            if not (child.tail or "").strip():
                child.tail = pad + "  "
        if not (element[-1].tail or "").strip():
            element[-1].tail = pad
    elif level and not (element.tail or "").strip():
        element.tail = pad


class _IdFactory:
    """DAWproject requires unique string ids across the whole document."""

    def __init__(self) -> None:
        self._counter = 0

    def next(self, prefix: str = "id") -> str:
        self._counter += 1
        return f"{prefix}{self._counter}"


def _add_parameter(
    parent: ET.Element, ids: _IdFactory, name: str, value: float, *, unit: str = "linear"
) -> ET.Element:
    return ET.SubElement(
        parent,
        "RealParameter",
        {"id": ids.next("p"), "name": name, "value": f"{value:.6f}", "unit": unit},
    )


def _build_device(parent: ET.Element, ids: _IdFactory, device) -> None:
    """Devices we cannot map to a real plugin become annotated placeholders.

    A DAW cannot instantiate "Synth (subtractive)" — no such plugin exists. But
    writing the element with its parameters and a comment means the user opens
    the project and sees exactly what was inferred, on the right track, in the
    right order, which is the useful part.
    """
    kind = "Equalizer" if device.kind == "eq" else "Compressor" if device.kind == "compressor" else None
    tag = "BuiltinDevice" if kind else "ClapPlugin" if device.plugin_uid else "BuiltinDevice"

    element = ET.SubElement(
        parent,
        tag,
        {
            "id": ids.next("dev"),
            "name": device.name,
            "deviceRole": "instrument" if device.kind == "instrument" else "audioFX",
            "deviceName": device.name,
            "enabled": "true" if device.enabled else "false",
        },
    )
    if device.plugin_uid:
        element.set("deviceID", device.plugin_uid)

    comment = ET.Comment(
        f" RETRACK inference (confidence {device.confidence:.2f}): {device.evidence} "
    )
    element.append(comment)

    parameters = ET.SubElement(element, "Parameters")
    for key, value in device.parameters.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            _add_parameter(parameters, ids, str(key), float(value))
        else:
            ET.SubElement(
                parameters,
                "StringParameter",
                {"id": ids.next("p"), "name": str(key), "value": str(value)[:400]},
            )


def _build_track(parent: ET.Element, ids: _IdFactory, track: Track) -> str:
    content_type = {
        TrackKind.MIDI: "notes",
        TrackKind.DRUM: "notes",
        TrackKind.AUDIO: "audio",
        TrackKind.GROUP: "tracks",
        TrackKind.RETURN: "audio",
        TrackKind.MASTER: "audio",
    }.get(track.kind, "notes")

    track_id = ids.next("track")
    element = ET.SubElement(
        parent,
        "Track",
        {
            "id": track_id,
            "name": track.name,
            "contentType": content_type,
            "loaded": "true",
            "color": track.colour,
        },
    )
    if track.annotation:
        element.append(ET.Comment(f" {track.annotation} "))

    channel = ET.SubElement(
        element,
        "Channel",
        {
            "id": ids.next("ch"),
            "role": "master" if track.kind == TrackKind.MASTER else
                    "effect" if track.kind == TrackKind.RETURN else "regular",
            "audioChannels": "2",
            "solo": "true" if track.solo else "false",
        },
    )
    _add_parameter(channel, ids, "volume", 10 ** (track.volume_db / 20.0))
    _add_parameter(channel, ids, "pan", (track.pan + 1.0) / 2.0, unit="normalized")
    ET.SubElement(
        channel, "BoolParameter", {"id": ids.next("p"), "name": "mute",
                                   "value": "true" if track.mute else "false"}
    )

    if track.devices:
        devices = ET.SubElement(channel, "Devices")
        for device in track.devices:
            _build_device(devices, ids, device)

    return track_id


def _build_clips(parent: ET.Element, ids: _IdFactory, track: Track, track_id: str) -> None:
    if not track.clips:
        return

    lanes = ET.SubElement(parent, "Lanes", {"id": ids.next("lanes"), "track": track_id,
                                            "timeUnit": "beats"})
    clips_element = ET.SubElement(lanes, "Clips", {"id": ids.next("clips")})

    for clip in track.clips:
        attributes = {
            "id": ids.next("clip"),
            "time": f"{clip.start:.6f}",
            "duration": f"{clip.length:.6f}",
            "playStart": "0.0",
            "name": clip.name or track.name,
        }
        if clip.loop and clip.notes:
            cycle = max((n.beat + n.length for n in clip.notes), default=clip.length)
            attributes["loopStart"] = "0.0"
            attributes["loopEnd"] = f"{cycle:.6f}"
        clip_element = ET.SubElement(clips_element, "Clip", attributes)

        if clip.notes:
            notes_element = ET.SubElement(clip_element, "Notes", {"id": ids.next("notes")})
            for note in clip.notes:
                ET.SubElement(
                    notes_element,
                    "Note",
                    {
                        "time": f"{note.beat:.6f}",
                        "duration": f"{note.length:.6f}",
                        "channel": "9" if track.kind == TrackKind.DRUM else "0",
                        "key": str(int(note.pitch)),
                        "vel": f"{note.velocity / 127.0:.4f}",
                        "rel": "0.5",
                    },
                )
        elif clip.audio_path:
            audio = ET.SubElement(
                clip_element,
                "Audio",
                {
                    "id": ids.next("audio"),
                    "duration": f"{clip.length:.6f}",
                    "sampleRate": "44100",
                    "channels": "2",
                    "algorithm": "stretch",
                },
            )
            ET.SubElement(audio, "File", {"path": clip.audio_path})


def _build_automation(parent: ET.Element, ids: _IdFactory, track: Track, track_id: str) -> None:
    for lane in track.automation:
        if not lane.points:
            continue
        points_element = ET.SubElement(
            parent,
            "Points",
            {"id": ids.next("points"), "track": track_id, "unit": lane.unit,
             "timeUnit": "beats"},
        )
        points_element.append(
            ET.Comment(f" RETRACK: {lane.target} (confidence {lane.confidence:.2f}) ")
        )
        for point in lane.points:
            ET.SubElement(
                points_element,
                "RealPoint",
                {
                    "time": f"{point.beat:.6f}",
                    "value": f"{point.value:.6f}",
                    "interpolation": "hold" if point.curve == "hold" else "linear",
                },
            )


def export_dawproject(project: Project, path: str | Path, **kwargs) -> Path:
    """Write *project* as a ``.dawproject`` archive."""
    path = Path(path).expanduser()
    if path.suffix != ".dawproject":
        path = path.with_suffix(".dawproject")
    path.parent.mkdir(parents=True, exist_ok=True)

    ids = _IdFactory()
    root = ET.Element("Project", {"version": DAWPROJECT_VERSION})

    application = ET.SubElement(root, "Application", {"name": "RETRACK Studio"})
    from retrack.version import __version__

    application.set("version", __version__)

    transport = ET.SubElement(root, "Transport")
    _add_parameter(transport, ids, "Tempo", project.bpm, unit="bpm")
    ET.SubElement(
        transport,
        "TimeSignatureParameter",
        {
            "id": ids.next("p"),
            "numerator": str(project.time_signature[0]),
            "denominator": str(project.time_signature[1]),
        },
    )

    structure = ET.SubElement(root, "Structure")
    track_ids: list[tuple[Track, str]] = []
    for track in [*project.tracks, *project.returns, project.master]:
        track_ids.append((track, _build_track(structure, ids, track)))

    arrangement = ET.SubElement(root, "Arrangement", {"id": ids.next("arr")})
    lanes_root = ET.SubElement(arrangement, "Lanes", {"id": ids.next("lanes"),
                                                     "timeUnit": "beats"})
    for track, track_id in track_ids:
        _build_clips(lanes_root, ids, track, track_id)
        _build_automation(lanes_root, ids, track, track_id)

    if project.markers:
        markers = ET.SubElement(arrangement, "Markers", {"id": ids.next("markers")})
        for marker in sorted(project.markers, key=lambda m: m.beat):
            ET.SubElement(
                markers,
                "Marker",
                {"time": f"{marker.beat:.6f}", "name": marker.name, "color": marker.colour},
            )

    scenes = ET.SubElement(root, "Scenes")
    scenes.append(ET.Comment(" RETRACK does not reconstruct clip-launcher scenes "))

    _indent(root)
    project_xml = ET.tostring(root, encoding="unicode", xml_declaration=True)

    metadata_root = ET.Element("MetaData")
    ET.SubElement(metadata_root, "Title").text = project.name
    ET.SubElement(metadata_root, "Producer").text = "Reconstructed by RETRACK Studio"
    ET.SubElement(metadata_root, "Comment").text = (
        "This session was inferred from rendered audio by RETRACK Studio. "
        "Device names and parameters are estimates, not recovered settings. "
        + " ".join(project.notes[:2])
    )
    _indent(metadata_root)
    metadata_xml = ET.tostring(metadata_root, encoding="unicode", xml_declaration=True)

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("project.xml", project_xml)
        archive.writestr("metadata.xml", metadata_xml)

    log.info("exported DAWproject: %s", path)
    return path
