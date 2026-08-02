"""Exporters: getting the reconstruction out of RETRACK and into your tools.

Every exporter is a clean-room implementation based on public documentation or
an open standard. Preference order, and why:

1. **DAWproject** — an open, MIT-licensed exchange format from Bitwig, read by
   Bitwig Studio, Studio One and a growing list of others. It carries tracks,
   clips, notes, automation *and* device chains, so it loses the least.
2. **MIDI** — universal. Loses devices and audio, keeps everything musical.
3. **Reaper RPP** — plain text, fully documented, trivially diffable.
4. **Ableton ALS** — gzipped XML, community-documented.
5. **rekordbox / Serato / Mixxx** — DJ library formats: cue points, beat grids
   and key tags rather than a session.
"""

from retrack.reverse.exporters.ableton import export_ableton
from retrack.reverse.exporters.dawproject import export_dawproject
from retrack.reverse.exporters.dj_library import (
    export_mixxx_cues,
    export_rekordbox_xml,
    export_serato_markers,
)
from retrack.reverse.exporters.json_project import export_json, export_recipe_json
from retrack.reverse.exporters.midi import export_midi
from retrack.reverse.exporters.reaper import export_reaper

#: ``format key -> (label, extension, callable)``
EXPORTERS = {
    "midi": ("MIDI file", ".mid", export_midi),
    "dawproject": ("DAWproject (Bitwig, Studio One)", ".dawproject", export_dawproject),
    "reaper": ("Reaper project", ".rpp", export_reaper),
    "ableton": ("Ableton Live set", ".als", export_ableton),
    "json": ("RETRACK project JSON", ".json", export_json),
    "recipe": ("Build recipe JSON", ".recipe.json", export_recipe_json),
    "rekordbox": ("rekordbox collection XML", ".xml", export_rekordbox_xml),
    "serato": ("Serato markers", ".serato", export_serato_markers),
    "mixxx": ("Mixxx cue list", ".mixxx.csv", export_mixxx_cues),
}

__all__ = [
    "EXPORTERS",
    "export_ableton",
    "export_dawproject",
    "export_json",
    "export_midi",
    "export_mixxx_cues",
    "export_reaper",
    "export_recipe_json",
    "export_rekordbox_xml",
    "export_serato_markers",
]
