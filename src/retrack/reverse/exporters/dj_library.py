"""DJ library exports: cue points, beat grids and key tags.

These are not session formats. They carry what a DJ software needs to load a
track and mix it: the tempo, where beat 1 is, the key, and a set of cue points
at the musically useful moments RETRACK found — the drop, the mix-in and
mix-out windows, and each section boundary.

That last part is the practical payoff of the structure analysis: instead of
scrubbing through a track in the club to find the breakdown, it is already a
labelled hot cue.

*rekordbox* and *Pioneer DJ* are trademarks of AlphaTheta Corporation.
*Serato* is a trademark of Serato Audio Research. *Traktor* is a trademark of
Native Instruments. RETRACK is not affiliated with any of them; these are
clean-room implementations of publicly documented formats.
"""

from __future__ import annotations

import base64
import csv
import struct
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET

from retrack.analysis.features import TrackAnalysis
from retrack.logging_setup import get_logger
from retrack.reverse.model import Project

log = get_logger(__name__)

#: Hot-cue colours, chosen to be distinguishable on a dark CDJ screen.
_CUE_COLOURS = {
    "drop": (255, 60, 40),
    "mix_in": (40, 200, 120),
    "mix_out": (240, 170, 40),
    "section": (60, 140, 240),
    "loop_in": (180, 80, 240),
}


def _timecode(seconds: float) -> str:
    """``m:ss.hh``. Rounds before splitting, so 59.999 s reads 1:00.00, not 0:60.00."""
    hundredths = int(round(seconds * 100))
    minutes, rest = divmod(hundredths, 6000)
    whole, fraction = divmod(rest, 100)
    return f"{minutes}:{whole:02d}.{fraction:02d}"


def _cue_list(project: Project, analysis: TrackAnalysis | None, limit: int = 8) -> list[dict]:
    """The cue points worth putting on the player, most useful first."""
    cues: list[dict] = []

    def add(seconds: float, name: str, kind: str) -> None:
        if seconds < 0:
            return
        if any(abs(c["seconds"] - seconds) < 0.4 for c in cues):
            return
        cues.append({"seconds": float(seconds), "name": name[:48], "kind": kind})

    # Beat 1 always gets a cue: it is the reference every DJ needs.
    add(project.grid_offset_s, "Beat 1", "section")

    for marker in project.markers:
        if marker.kind == "drop":
            add(project.beats_to_seconds(marker.beat), "DROP", "drop")
    for marker in project.markers:
        if marker.kind == "mix_in":
            add(project.beats_to_seconds(marker.beat), "Mix in", "mix_in")
        elif marker.kind == "mix_out":
            add(project.beats_to_seconds(marker.beat), "Mix out", "mix_out")
    for marker in project.markers:
        if marker.kind == "section" and len(cues) < limit:
            add(project.beats_to_seconds(marker.beat), marker.name, "section")

    return cues[:limit]


# ---------------------------------------------------------------------------
# rekordbox
# ---------------------------------------------------------------------------


def export_rekordbox_xml(
    project: Project, path: str | Path, *, analysis: TrackAnalysis | None = None, **kwargs
) -> Path:
    """Write a rekordbox collection XML containing this one track.

    Import it in rekordbox via *File > Import Collection*. The beat grid, key,
    tempo and hot cues come across; rekordbox will still analyse the waveform
    itself, which is expected.
    """
    path = Path(path).expanduser()
    if path.suffix.lower() != ".xml":
        path = path.with_suffix(".xml")
    path.parent.mkdir(parents=True, exist_ok=True)

    from retrack.version import __version__

    root = ET.Element("DJ_PLAYLISTS", {"Version": "1.0.0"})
    ET.SubElement(root, "PRODUCT", {
        "Name": "RETRACK Studio", "Version": __version__, "Company": "retrack",
    })

    collection = ET.SubElement(root, "COLLECTION", {"Entries": "1"})

    audio_path = project.source_audio or ""
    location = ""
    if audio_path:
        resolved = Path(audio_path).resolve()
        # rekordbox wants a percent-encoded file:// URI.
        location = "file://localhost/" + quote(str(resolved).replace("\\", "/"), safe="/:")

    attributes = {
        "TrackID": "1",
        "Name": analysis.title if analysis and analysis.title else project.name,
        "Artist": analysis.artist if analysis and analysis.artist else "",
        "Kind": "WAV File",
        "TotalTime": str(int(project.beats_to_seconds(project.length_beats))),
        "AverageBpm": f"{project.bpm:.2f}",
        "Location": location,
    }
    if analysis and analysis.tonal:
        attributes["Tonality"] = analysis.tonal.key_name.replace(" major", "").replace(
            " minor", "m"
        )
    if analysis:
        attributes["Comments"] = (
            f"RETRACK: {analysis.headline()}"
            + (f" | {analysis.structure.form}" if analysis.structure else "")
        )[:250]

    track_element = ET.SubElement(collection, "TRACK", attributes)

    # Beat grid: rekordbox stores TEMPO nodes as (position, bpm, beat-in-bar).
    ET.SubElement(
        track_element,
        "TEMPO",
        {
            "Inizio": f"{project.grid_offset_s:.3f}",
            "Bpm": f"{project.bpm:.2f}",
            "Metro": f"{project.time_signature[0]}/{project.time_signature[1]}",
            "Battito": "1",
        },
    )

    for index, cue in enumerate(_cue_list(project, analysis)):
        r, g, b = _CUE_COLOURS.get(cue["kind"], (60, 140, 240))
        ET.SubElement(
            track_element,
            "POSITION_MARK",
            {
                "Name": cue["name"],
                "Type": "0",  # 0 = cue point
                "Start": f"{cue['seconds']:.3f}",
                "Num": str(index),
                "Red": str(r), "Green": str(g), "Blue": str(b),
            },
        )

    playlists = ET.SubElement(root, "PLAYLISTS")
    root_node = ET.SubElement(
        playlists, "NODE", {"Type": "0", "Name": "ROOT", "Count": "1"}
    )
    playlist = ET.SubElement(
        root_node, "NODE",
        {"Name": "RETRACK", "Type": "1", "KeyType": "0", "Entries": "1"},
    )
    ET.SubElement(playlist, "TRACK", {"Key": "1"})

    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)
    log.info("exported rekordbox XML: %s", path)
    return path


# ---------------------------------------------------------------------------
# Serato
# ---------------------------------------------------------------------------


def _serato_markers2(cues: list[dict], bpm: float) -> bytes:
    """Build the ``Serato Markers2`` GEOB payload.

    Layout, per the community reverse-engineering of the format: a version
    header, then a sequence of null-terminated entry names each followed by a
    big-endian length and that entry's body. The whole thing is base64'd and
    stored in an ID3 GEOB frame.
    """
    body = bytearray()
    body += b"\x01\x01"  # version

    for index, cue in enumerate(cues[:8]):
        r, g, b = _CUE_COLOURS.get(cue["kind"], (60, 140, 240))
        entry = bytearray()
        entry += b"\x00"                                    # field 1
        entry += struct.pack(">B", index)                   # cue index
        entry += b"\x00"
        entry += struct.pack(">I", int(cue["seconds"] * 1000))  # position, ms
        entry += b"\x00"
        entry += bytes([0x00, r, g, b])                     # colour
        entry += b"\x00\x00"
        entry += cue["name"].encode("utf-8", "replace") + b"\x00"

        body += b"CUE\x00"
        body += struct.pack(">I", len(entry))
        body += bytes(entry)

    colour = bytearray(b"\x00\xff\xff\xff\x00")
    body += b"COLOR\x00" + struct.pack(">I", len(colour)) + bytes(colour)

    bpm_lock = b"\x00"
    body += b"BPMLOCK\x00" + struct.pack(">I", len(bpm_lock)) + bpm_lock

    return bytes(body)


def export_serato_markers(
    project: Project, path: str | Path, *, analysis: TrackAnalysis | None = None, **kwargs
) -> Path:
    """Write Serato cue data.

    Serato stores this inside the audio file's ID3 tags. Writing arbitrary tags
    into the user's audio file without being asked would be rude and risky, so
    this writes a sidecar containing the base64 GEOB payloads plus a readable
    listing. ``tools/write_serato_tags.py`` applies them to a file when you
    explicitly ask it to.
    """
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)

    cues = _cue_list(project, analysis)
    payload = _serato_markers2(cues, project.bpm)
    encoded = base64.b64encode(payload).decode("ascii")

    lines = [
        "# Serato marker data generated by RETRACK Studio",
        f"# source: {project.source_audio or project.name}",
        f"# bpm: {project.bpm:.2f}",
        "#",
        "# Apply with:  python tools/write_serato_tags.py <audio-file> <this-file>",
        "#",
        "# Cue points:",
    ]
    for index, cue in enumerate(cues):
        lines.append(f"#   {index}: {_timecode(cue['seconds'])}  {cue['name']}")
    lines.append("")
    lines.append("GEOB:Serato Markers2")
    lines.append(encoded)
    lines.append("")
    lines.append("GEOB:Serato BeatGrid")
    grid = struct.pack(">2sI", b"\x01\x00", 1) + struct.pack(
        ">ff", project.grid_offset_s, project.bpm
    )
    lines.append(base64.b64encode(grid).decode("ascii"))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("exported Serato markers: %s (%d cues)", path, len(cues))
    return path


# ---------------------------------------------------------------------------
# Mixxx
# ---------------------------------------------------------------------------


def export_mixxx_cues(
    project: Project, path: str | Path, *, analysis: TrackAnalysis | None = None, **kwargs
) -> Path:
    """Write a CSV of cues that Mixxx (and anything else) can import.

    Mixxx keeps cues in its SQLite library rather than in files, and writing
    directly into a running Mixxx's database would risk corrupting it. A CSV is
    honest and portable; ``tools/import_to_mixxx.py`` loads it into the library
    when Mixxx is closed.
    """
    path = Path(path).expanduser()
    if path.suffix.lower() != ".csv":
        path = path.with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)

    cues = _cue_list(project, analysis, limit=16)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["file", "hotcue", "position_seconds", "label", "kind", "bpm", "key", "colour"]
        )
        key = analysis.tonal.key_name if analysis and analysis.tonal else ""
        for index, cue in enumerate(cues):
            r, g, b = _CUE_COLOURS.get(cue["kind"], (60, 140, 240))
            writer.writerow([
                project.source_audio or "",
                index,
                f"{cue['seconds']:.4f}",
                cue["name"],
                cue["kind"],
                f"{project.bpm:.2f}",
                key,
                f"#{r:02x}{g:02x}{b:02x}",
            ])

    log.info("exported Mixxx cue list: %s (%d cues)", path, len(cues))
    return path
