"""RETRACK Studio — reverse engineering and guided learning for DJ / electronic music.

RETRACK takes a finished audio file and works *backwards*: it recovers the
tempo grid, the key, the harmonic and rhythmic content, the arrangement, the
individual instrument layers, the effect chains and the mix decisions, then
rebuilds all of that as an editable project you can inspect, learn from,
perform with and export.

Design principles
-----------------
1. **Offline and free.** No paid API, no metered tokens, no cloud dependency.
2. **Graceful degradation.** Every neural component has a classical DSP
   fallback. The program must produce a useful answer on a laptop with no GPU.
3. **Honest confidence.** Every estimate carries a confidence value and the
   name of the method that produced it. Reverse engineering is inference, not
   recovery of the original session — the UI never pretends otherwise.
4. **Interoperable.** Results leave the program as open formats (MIDI,
   DAWproject, MusicXML, JSON, WAV) rather than staying locked in.
"""

from retrack.version import __version__, __version_info__

__all__ = ["__version__", "__version_info__"]
