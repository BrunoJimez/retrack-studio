"""Score generation: notation from the transcribed parts.

Produces MusicXML — the interchange format every notation program reads
(MuseScore, Sibelius, Finale, Dorico) — plus a plain-text chord chart and lead
sheet that need no extra software at all.

music21 is used when installed, because it handles key signatures, enharmonic
spelling and rhythmic quantisation properly. Without it, RETRACK writes
MusicXML directly: less musically refined, but valid and openable.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from retrack.analysis.features import PITCH_CLASSES, Chord, MelodicPart, TrackAnalysis
from retrack.logging_setup import get_logger
from retrack.system import deps

log = get_logger(__name__)

#: Note-type names by duration in quarter notes.
_DURATION_TYPES = (
    (4.0, "whole", 0), (3.0, "half", 1), (2.0, "half", 0), (1.5, "quarter", 1),
    (1.0, "quarter", 0), (0.75, "eighth", 1), (0.5, "eighth", 0),
    (0.375, "16th", 1), (0.25, "16th", 0), (0.125, "32nd", 0),
)

#: Circle-of-fifths position for each major key, used for the key signature.
_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}


def _duration_type(quarters: float) -> tuple[str, int]:
    """Closest notated duration. Returns ``(type_name, dot_count)``."""
    best = min(_DURATION_TYPES, key=lambda item: abs(item[0] - quarters))
    return best[1], best[2]


def _pitch_element(parent: ET.Element, midi: int, *, prefer_flats: bool = False) -> None:
    names_sharp = ("C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B")
    alters_sharp = (0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0)
    names_flat = ("C", "D", "D", "E", "E", "F", "G", "G", "A", "A", "B", "B")
    alters_flat = (0, -1, 0, -1, 0, 0, -1, 0, -1, 0, -1, 0)

    pitch_class = int(midi) % 12
    octave = int(midi) // 12 - 1
    names, alters = (
        (names_flat, alters_flat) if prefer_flats else (names_sharp, alters_sharp)
    )

    pitch = ET.SubElement(parent, "pitch")
    ET.SubElement(pitch, "step").text = names[pitch_class]
    if alters[pitch_class]:
        ET.SubElement(pitch, "alter").text = str(alters[pitch_class])
    ET.SubElement(pitch, "octave").text = str(octave)


def build_musicxml(
    parts: dict[str, MelodicPart],
    *,
    title: str,
    bpm: float,
    key_root: int,
    key_mode: str,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    chords: list[Chord] | None = None,
    max_bars: int = 64,
    divisions: int = 480,
) -> ET.ElementTree:
    """Assemble a MusicXML document from the transcribed parts."""
    root = ET.Element("score-partwise", {"version": "4.0"})

    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = title

    identification = ET.SubElement(root, "identification")
    creator = ET.SubElement(identification, "creator", {"type": "software"})
    from retrack.version import __version__

    creator.text = f"RETRACK Studio {__version__}"
    encoding = ET.SubElement(identification, "encoding")
    ET.SubElement(encoding, "software").text = f"RETRACK Studio {__version__}"
    ET.SubElement(identification, "rights").text = (
        "Transcribed automatically from audio. Accuracy is not guaranteed."
    )

    part_list = ET.SubElement(root, "part-list")
    usable = {
        name: part for name, part in parts.items() if part.notes
    }
    if not usable:
        # Still emit a valid, empty score rather than failing.
        usable = {"empty": MelodicPart(name="empty")}

    for index, (name, part) in enumerate(usable.items(), start=1):
        score_part = ET.SubElement(part_list, "score-part", {"id": f"P{index}"})
        ET.SubElement(score_part, "part-name").text = f"{name} ({part.role})"

    # Minor keys share a signature with their relative major.
    signature_root = (key_root + 3) % 12 if key_mode == "minor" else key_root
    fifths = _FIFTHS.get(signature_root, 0)
    prefer_flats = fifths < 0

    seconds_per_beat = 60.0 / max(bpm, 1e-6)
    bar_seconds = seconds_per_beat * beats_per_bar

    for index, (_name, part) in enumerate(usable.items(), start=1):
        part_element = ET.SubElement(root, "part", {"id": f"P{index}"})
        notes = sorted(part.notes, key=lambda n: n.start)
        total_bars = (
            min(max_bars, int(np.ceil((notes[-1].end) / bar_seconds)) if notes else 1) or 1
        )

        for bar in range(total_bars):
            measure = ET.SubElement(part_element, "measure", {"number": str(bar + 1)})

            if bar == 0:
                attributes = ET.SubElement(measure, "attributes")
                ET.SubElement(attributes, "divisions").text = str(divisions)
                key_element = ET.SubElement(attributes, "key")
                ET.SubElement(key_element, "fifths").text = str(fifths)
                ET.SubElement(key_element, "mode").text = key_mode
                time_element = ET.SubElement(attributes, "time")
                ET.SubElement(time_element, "beats").text = str(beats_per_bar)
                ET.SubElement(time_element, "beat-type").text = str(beat_unit)
                clef = ET.SubElement(attributes, "clef")
                bass_clef = part.pitch_high < 60 or part.role == "bassline"
                ET.SubElement(clef, "sign").text = "F" if bass_clef else "G"
                ET.SubElement(clef, "line").text = "4" if bass_clef else "2"

                direction = ET.SubElement(measure, "direction", {"placement": "above"})
                direction_type = ET.SubElement(direction, "direction-type")
                metronome = ET.SubElement(direction_type, "metronome")
                ET.SubElement(metronome, "beat-unit").text = "quarter"
                ET.SubElement(metronome, "per-minute").text = f"{bpm:.0f}"
                ET.SubElement(direction, "sound", {"tempo": f"{bpm:.2f}"})

            bar_start = bar * bar_seconds
            bar_end = bar_start + bar_seconds

            if chords and index == 1:
                for chord in chords:
                    if bar_start <= chord.time < bar_end:
                        harmony = ET.SubElement(measure, "harmony")
                        harmony_root = ET.SubElement(harmony, "root")
                        letter = PITCH_CLASSES[chord.root % 12]
                        ET.SubElement(harmony_root, "root-step").text = letter[0]
                        if len(letter) > 1:
                            ET.SubElement(harmony_root, "root-alter").text = "1"
                        kind_map = {
                            "maj": "major", "min": "minor", "dim": "diminished",
                            "aug": "augmented", "maj7": "major-seventh",
                            "min7": "minor-seventh", "dom7": "dominant",
                            "sus4": "suspended-fourth", "sus2": "suspended-second",
                        }
                        ET.SubElement(harmony, "kind").text = kind_map.get(
                            chord.quality, "other"
                        )
                        break

            in_bar = [n for n in notes if bar_start <= n.start < bar_end]
            cursor = bar_start

            if not in_bar:
                rest = ET.SubElement(measure, "note")
                ET.SubElement(rest, "rest", {"measure": "yes"})
                ET.SubElement(rest, "duration").text = str(divisions * beats_per_bar)
                ET.SubElement(rest, "type").text = "whole"
                continue

            for note in in_bar:
                gap = note.start - cursor
                if gap > seconds_per_beat * 0.11:
                    rest = ET.SubElement(measure, "note")
                    ET.SubElement(rest, "rest")
                    quarters = gap / seconds_per_beat
                    ET.SubElement(rest, "duration").text = str(
                        max(1, int(round(quarters * divisions)))
                    )
                    type_name, dots = _duration_type(quarters)
                    ET.SubElement(rest, "type").text = type_name
                    for _ in range(dots):
                        ET.SubElement(rest, "dot")

                note_element = ET.SubElement(measure, "note")
                _pitch_element(note_element, note.pitch, prefer_flats=prefer_flats)
                length = min(note.duration, bar_end - note.start)
                quarters = max(length / seconds_per_beat, 0.0625)
                ET.SubElement(note_element, "duration").text = str(
                    max(1, int(round(quarters * divisions)))
                )
                type_name, dots = _duration_type(quarters)
                ET.SubElement(note_element, "type").text = type_name
                for _ in range(dots):
                    ET.SubElement(note_element, "dot")
                cursor = note.start + length

    return ET.ElementTree(root)


def export_musicxml(
    analysis: TrackAnalysis, path: str | Path, *, max_bars: int = 64
) -> Path | None:
    """Write a MusicXML score for the transcribed parts."""
    if not analysis.parts:
        log.info("no transcribed parts, skipping score export")
        return None

    path = Path(path).expanduser()
    if path.suffix.lower() not in (".xml", ".musicxml"):
        path = path.with_suffix(".musicxml")
    path.parent.mkdir(parents=True, exist_ok=True)

    if deps.has("music21"):
        try:
            return _export_via_music21(analysis, path, max_bars=max_bars)
        except Exception as exc:
            log.warning("music21 export failed (%s); using the built-in writer", exc)

    tree = build_musicxml(
        analysis.parts,
        title=analysis.display_name,
        bpm=analysis.bpm or 120.0,
        key_root=analysis.tonal.key_root if analysis.tonal else 0,
        key_mode=analysis.tonal.key_mode if analysis.tonal else "major",
        beats_per_bar=(
            analysis.rhythm.time_signature.beats_per_bar if analysis.rhythm else 4
        ),
        chords=analysis.tonal.chords if analysis.tonal else None,
        max_bars=max_bars,
    )
    tree.write(path, encoding="UTF-8", xml_declaration=True)
    log.info("exported MusicXML: %s", path)
    return path


def _export_via_music21(analysis: TrackAnalysis, path: Path, *, max_bars: int) -> Path:
    """Higher-quality path: music21 handles spelling and quantisation properly."""
    from music21 import chord as m21chord
    from music21 import key as m21key
    from music21 import meter, note, stream, tempo

    score = stream.Score()
    score.insert(0, tempo.MetronomeMark(number=analysis.bpm or 120.0))
    if analysis.tonal:
        score.insert(
            0,
            m21key.Key(
                PITCH_CLASSES[analysis.tonal.key_root % 12].replace("#", "#"),
                analysis.tonal.key_mode,
            ),
        )
    beats_per_bar = analysis.rhythm.time_signature.beats_per_bar if analysis.rhythm else 4
    score.insert(0, meter.TimeSignature(f"{beats_per_bar}/4"))

    seconds_per_beat = 60.0 / max(analysis.bpm or 120.0, 1e-6)
    limit = max_bars * beats_per_bar * seconds_per_beat

    for name, part_data in analysis.parts.items():
        if not part_data.notes:
            continue
        part = stream.Part()
        part.partName = f"{name} ({part_data.role})"
        for item in sorted(part_data.notes, key=lambda n: n.start):
            if item.start > limit:
                break
            element = note.Note(int(item.pitch))
            element.quarterLength = max(0.0625, item.duration / seconds_per_beat)
            element.volume.velocity = int(item.velocity)
            part.insert(item.start / seconds_per_beat, element)
        score.append(part)

    if analysis.tonal and analysis.tonal.chords:
        chord_part = stream.Part()
        chord_part.partName = "Chords"
        for item in analysis.tonal.chords:
            if item.time > limit:
                break
            intervals = {"maj": [0, 4, 7], "min": [0, 3, 7], "dim": [0, 3, 6],
                         "aug": [0, 4, 8], "maj7": [0, 4, 7, 11],
                         "min7": [0, 3, 7, 10], "dom7": [0, 4, 7, 10]}.get(
                item.quality, [0, 4, 7]
            )
            pitches = [60 + (item.root % 12) + i for i in intervals]
            element = m21chord.Chord(pitches)
            element.quarterLength = max(0.25, item.duration / seconds_per_beat)
            chord_part.insert(item.time / seconds_per_beat, element)
        score.append(chord_part)

    score.write("musicxml", fp=str(path))
    log.info("exported MusicXML via music21: %s", path)
    return path


# ---------------------------------------------------------------------------
# Text formats
# ---------------------------------------------------------------------------


def chord_chart(analysis: TrackAnalysis, *, bars_per_line: int = 4) -> str:
    """A plain-text chord chart, laid out by bar."""
    if not analysis.tonal or not analysis.tonal.chords:
        return "No chords detected."

    tonal = analysis.tonal
    bar_duration = analysis.rhythm.bar_duration if analysis.rhythm else 2.0
    lines = [
        f"{analysis.display_name}",
        f"{analysis.bpm:.0f} BPM   {tonal.key_name}   Camelot {tonal.camelot}",
        "",
    ]

    total_bars = int(np.ceil(analysis.duration / bar_duration)) if bar_duration else 0
    numerals = tonal.roman_numerals()

    current: list[str] = []
    current_numerals: list[str] = []
    for bar in range(min(total_bars, 128)):
        start = bar * bar_duration
        end = start + bar_duration
        in_bar = [
            (c.label, numerals[i] if i < len(numerals) else "")
            for i, c in enumerate(tonal.chords)
            if start <= c.time < end
        ]
        if in_bar:
            current.append("/".join(x[0] for x in in_bar))
            current_numerals.append("/".join(x[1] for x in in_bar))
        else:
            current.append("%")
            current_numerals.append("%")

        if len(current) == bars_per_line:
            bar_number = bar - bars_per_line + 2
            lines.append(
                f"{bar_number:>4} | " + " | ".join(f"{c:<10}" for c in current) + "|"
            )
            lines.append(
                "     | " + " | ".join(f"{c:<10}" for c in current_numerals) + "|"
            )
            lines.append("")
            current, current_numerals = [], []

    if current:
        lines.append("     | " + " | ".join(f"{c:<10}" for c in current) + "|")
    return "\n".join(lines)


def lead_sheet(analysis: TrackAnalysis) -> str:
    """Chords, lyrics and section markers interleaved on a timeline."""
    lines = [
        f"{analysis.display_name}",
        f"{analysis.bpm:.0f} BPM   {analysis.key_name}   {analysis.camelot}",
        "=" * 64,
        "",
    ]

    events: list[tuple[float, str, str]] = []
    if analysis.structure:
        for segment in analysis.structure.segments:
            events.append((segment.start, "section", segment.label.upper()))
    if analysis.tonal:
        for chord in analysis.tonal.chords:
            events.append((chord.time, "chord", chord.label))
    if analysis.lyrics and not analysis.lyrics.is_instrumental:
        for line in analysis.lyrics.lines:
            events.append((line.start, "lyric", line.text))

    events.sort(key=lambda item: item[0])

    pending_chords: list[str] = []
    for time, kind, text in events:
        stamp = f"{int(time // 60)}:{time % 60:04.1f}"
        if kind == "section":
            if pending_chords:
                lines.append("        " + "  ".join(pending_chords))
                pending_chords = []
            lines.append("")
            lines.append(f"[{text}]  ({stamp})")
        elif kind == "chord":
            pending_chords.append(text)
            if len(pending_chords) >= 8:
                lines.append("        " + "  ".join(pending_chords))
                pending_chords = []
        else:
            if pending_chords:
                lines.append("        " + "  ".join(pending_chords))
                pending_chords = []
            lines.append(f"  {stamp}  {text}")

    if pending_chords:
        lines.append("        " + "  ".join(pending_chords))

    if analysis.lyrics and analysis.lyrics.is_instrumental:
        lines.append("")
        lines.append("(instrumental — no lyrics detected)")
    return "\n".join(lines)


def drum_tab(analysis: TrackAnalysis) -> str:
    """A step-sequencer style drum tab of the one-bar pattern."""
    if not analysis.drums or not analysis.drums.patterns:
        return "No drum pattern detected."

    from retrack.analysis.drums import pattern_to_string

    drums = analysis.drums
    lines = [
        f"Drum pattern — {drums.groove_name} "
        f"({drums.steps_per_bar} steps per bar, {analysis.bpm:.0f} BPM)",
        "",
    ]
    header = "".join(
        ("|" if i and i % 4 == 0 else "") + str(i // 4 + 1 if i % 4 == 0 else ".")
        for i in range(drums.steps_per_bar)
    )
    lines.append(f"{'':<12} {header}")
    for kind, pattern in sorted(drums.patterns.items(), key=lambda kv: -sum(kv[1])):
        if not any(v > 0.05 for v in pattern):
            continue
        humanisation = drums.humanisation_ms.get(kind, 0.0)
        lines.append(
            f"{kind:<12} {pattern_to_string(pattern, drums.steps_per_bar)}"
            f"   ({humanisation:.0f} ms off-grid)"
        )
    lines.append("")
    lines.append("X = accented   x = soft   . = silent")
    return "\n".join(lines)
