"""Report figures.

Every chart is rendered with Matplotlib into an in-memory PNG and returned as
a base64 data URI, so an HTML report is a single self-contained file with no
sidecar images to lose. The same PNG bytes feed the PDF writer.

The palette is fixed and dark-first: reports are read in studios and in
clubs, and a white page at 2 a.m. is genuinely unpleasant.
"""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np

from retrack.analysis.features import PITCH_CLASSES, TrackAnalysis
from retrack.logging_setup import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

BACKGROUND = "#14161a"
PANEL = "#1c1f26"
FOREGROUND = "#e8e6e3"
MUTED = "#8b9099"
GRID = "#2a2e37"

ACCENT = "#5a9de0"
ACCENT_2 = "#e06c5a"
ACCENT_3 = "#6ad0c0"
ACCENT_4 = "#c8a45a"
ACCENT_5 = "#9d7ae0"

SERIES = (ACCENT, ACCENT_2, ACCENT_3, ACCENT_4, ACCENT_5, "#d05a9d", "#8ad05a")

SEGMENT_COLOURS = {
    "intro": "#4a6fa0", "buildup": "#c8a45a", "drop": "#e05a4a",
    "breakdown": "#6ad0c0", "break": "#5a8ad0", "outro": "#7a7f88",
    "verse": "#7aa0d0", "chorus": "#e08a5a", "bridge": "#9d7ae0",
    "inst": "#6a8fa0", "solo": "#d05a9d", "fill": "#a0a5ae", "transition": "#8a8f98",
}


def _setup():
    """Import Matplotlib with a non-interactive backend. Returns the module."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": FOREGROUND,
        "axes.titlecolor": FOREGROUND,
        "text.color": FOREGROUND,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "figure.autolayout": True,
        "savefig.facecolor": BACKGROUND,
    })
    return plt


def _to_data_uri(figure) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(figure)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _to_png(figure) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(figure)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Individual charts
# ---------------------------------------------------------------------------


def arrangement_chart(analysis: TrackAnalysis, *, width: float = 11.0):
    """Section blocks along a timeline, with the energy curve on top.

    This is the single most useful figure in the report: it is the track's
    shape at a glance, and it is what a DJ actually needs to plan a mix.
    """
    plt = _setup()
    if not analysis.structure or not analysis.structure.segments:
        return None

    figure, axes = plt.subplots(figsize=(width, 2.6))
    structure = analysis.structure

    for segment in structure.segments:
        colour = SEGMENT_COLOURS.get(segment.label, MUTED)
        axes.axvspan(segment.start, segment.end, color=colour, alpha=0.55, lw=0)
        middle = (segment.start + segment.end) / 2
        axes.text(
            middle, 0.88, segment.label,
            ha="center", va="top", fontsize=8, color=FOREGROUND, weight="bold",
        )
        if segment.bar_length:
            axes.text(
                middle, 0.76, f"{segment.bar_length} bars",
                ha="center", va="top", fontsize=7, color=FOREGROUND, alpha=0.75,
            )

    if structure.energy_curve.size and structure.energy_times.size:
        size = min(structure.energy_curve.size, structure.energy_times.size)
        axes.plot(
            structure.energy_times[:size], structure.energy_curve[:size] * 0.65,
            color=FOREGROUND, lw=1.6, alpha=0.9, label="energy",
        )

    if structure.main_drop_time is not None:
        axes.axvline(structure.main_drop_time, color="#ff4040", lw=2.0, ls="--")
        axes.text(
            structure.main_drop_time, 0.05, " DROP",
            color="#ff6060", fontsize=8, weight="bold", va="bottom",
        )

    for time in structure.mix_in_points[:6]:
        axes.axvline(time, color=ACCENT_3, lw=1.0, ls=":", alpha=0.8)

    axes.set_xlim(0, analysis.duration)
    axes.set_ylim(0, 1)
    axes.set_yticks([])
    axes.set_xlabel("time (s)")
    axes.set_title(f"Arrangement — {structure.form}", loc="left")
    axes.grid(axis="x", alpha=0.25)
    return figure


def energy_and_loudness_chart(analysis: TrackAnalysis, *, width: float = 11.0):
    """Short-term loudness over time against the streaming target."""
    plt = _setup()
    if not analysis.mix or not analysis.mix.loudness:
        return None
    loudness = analysis.mix.loudness
    integrated = loudness.get("integrated_lufs")
    if integrated is None:
        return None

    figure, axes = plt.subplots(figsize=(width, 2.4))
    if analysis.structure and analysis.structure.energy_curve.size:
        size = min(
            analysis.structure.energy_curve.size, analysis.structure.energy_times.size
        )
        axes.fill_between(
            analysis.structure.energy_times[:size],
            analysis.structure.energy_curve[:size],
            color=ACCENT, alpha=0.30, lw=0,
        )
        axes.plot(
            analysis.structure.energy_times[:size],
            analysis.structure.energy_curve[:size],
            color=ACCENT, lw=1.4,
        )
    axes.set_ylabel("relative energy", color=ACCENT)
    axes.set_xlabel("time (s)")
    axes.set_xlim(0, analysis.duration)
    axes.set_ylim(0, 1.05)

    twin = axes.twinx()
    twin.axhline(integrated, color=ACCENT_2, lw=1.6, label=f"integrated {integrated:.1f} LUFS")
    twin.axhline(-14.0, color=ACCENT_4, lw=1.1, ls="--", label="streaming target -14")
    twin.set_ylabel("LUFS", color=ACCENT_2)
    twin.set_ylim(min(-30, integrated - 8), max(-4, integrated + 4))
    twin.tick_params(colors=MUTED)
    twin.legend(loc="lower right", fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=FOREGROUND)

    axes.set_title("Energy and loudness", loc="left")
    axes.grid(alpha=0.2)
    return figure


def spectrum_chart(analysis: TrackAnalysis, audio: np.ndarray | None, sr: int, *, width: float = 5.4):
    """Long-term average spectrum with the band balance behind it."""
    plt = _setup()
    if audio is None or audio.size < sr:
        return None

    from scipy import signal as scipy_signal

    figure, axes = plt.subplots(figsize=(width, 3.0))
    take = min(audio.size, sr * 120)
    freqs, psd = scipy_signal.welch(audio[:take], sr, nperseg=8192)
    db = 10 * np.log10(np.maximum(psd, 1e-20))
    db -= db.max()

    axes.semilogx(freqs[1:], db[1:], color=ACCENT, lw=1.3)
    axes.fill_between(freqs[1:], db[1:], -100, color=ACCENT, alpha=0.18)

    if analysis.mix and analysis.mix.lossy_cutoff_hz:
        axes.axvline(analysis.mix.lossy_cutoff_hz, color=ACCENT_2, ls="--", lw=1.4)
        axes.text(
            analysis.mix.lossy_cutoff_hz * 1.03, -8,
            f"codec cutoff\n{analysis.mix.lossy_cutoff_hz / 1000:.1f} kHz",
            fontsize=7, color=ACCENT_2,
        )

    axes.set_xlim(20, min(sr / 2, 22000))
    axes.set_ylim(-90, 3)
    axes.set_xlabel("frequency (Hz)")
    axes.set_ylabel("dB (relative)")
    axes.set_title("Long-term average spectrum", loc="left")
    axes.grid(which="both", alpha=0.2)
    return figure


def band_balance_chart(analysis: TrackAnalysis, *, width: float = 5.4):
    """Energy per band, with per-band stereo width overlaid."""
    plt = _setup()
    if not analysis.timbre or not analysis.timbre.band_balance:
        return None

    figure, axes = plt.subplots(figsize=(width, 3.0))
    names = list(analysis.timbre.band_balance)
    values = [analysis.timbre.band_balance[n] * 100 for n in names]
    positions = np.arange(len(names))

    axes.bar(positions, values, color=ACCENT, alpha=0.85, width=0.62)
    axes.set_xticks(positions)
    axes.set_xticklabels([n.replace("_", " ") for n in names], rotation=35, ha="right")
    axes.set_ylabel("share of energy (%)")
    axes.set_title("Spectral balance and stereo width", loc="left")
    axes.grid(axis="y", alpha=0.2)

    if analysis.mix and analysis.mix.width_per_band:
        twin = axes.twinx()
        widths = [analysis.mix.width_per_band.get(n, 0.0) for n in names]
        twin.plot(positions, widths, color=ACCENT_4, marker="o", lw=1.5, ms=4)
        twin.set_ylabel("stereo width", color=ACCENT_4)
        twin.set_ylim(0, max(0.6, max(widths) * 1.2 if widths else 0.6))
        twin.tick_params(colors=MUTED)
    return figure


def key_wheel_chart(analysis: TrackAnalysis, *, width: float = 4.6):
    """Pitch-class distribution as a polar plot, with the key highlighted."""
    plt = _setup()
    if not analysis.tonal or analysis.tonal.pitch_class_distribution.size < 12:
        return None

    distribution = np.asarray(analysis.tonal.pitch_class_distribution[:12], dtype=float)
    total = distribution.sum()
    if total <= 0:
        return None
    distribution = distribution / total

    figure = plt.figure(figsize=(width, width))
    axes = figure.add_subplot(111, projection="polar")
    axes.set_facecolor(PANEL)

    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    root = analysis.tonal.key_root % 12
    intervals = (
        (0, 2, 4, 5, 7, 9, 11) if analysis.tonal.key_mode == "major" else (0, 2, 3, 5, 7, 8, 10)
    )
    in_scale = {(root + i) % 12 for i in intervals}

    colours = [
        ACCENT_2 if i == root else (ACCENT if i in in_scale else MUTED) for i in range(12)
    ]
    axes.bar(angles, distribution, width=2 * np.pi / 12 * 0.85, color=colours, alpha=0.88)
    axes.set_xticks(angles)
    axes.set_xticklabels(PITCH_CLASSES, color=FOREGROUND)
    axes.set_yticklabels([])
    axes.set_title(
        f"{analysis.tonal.key_name}  ·  Camelot {analysis.tonal.camelot}",
        color=FOREGROUND, pad=18,
    )
    axes.grid(alpha=0.25)
    return figure


def drum_pattern_chart(analysis: TrackAnalysis, *, width: float = 8.0):
    """The one-bar pattern as a step-sequencer grid."""
    plt = _setup()
    if not analysis.drums or not analysis.drums.patterns:
        return None

    drums = analysis.drums
    kinds = [k for k, v in drums.patterns.items() if any(x > 0.05 for x in v)]
    if not kinds:
        return None
    kinds = sorted(kinds, key=lambda k: -sum(drums.patterns[k]))[:10]

    steps = drums.steps_per_bar
    matrix = np.array([drums.patterns[k] for k in kinds])

    figure, axes = plt.subplots(figsize=(width, 0.42 * len(kinds) + 1.2))
    axes.imshow(
        matrix, aspect="auto", cmap="magma", vmin=0, vmax=1,
        interpolation="nearest", origin="upper",
    )
    axes.set_yticks(range(len(kinds)))
    axes.set_yticklabels([k.replace("_", " ") for k in kinds])
    axes.set_xticks(range(steps))
    axes.set_xticklabels(
        [str(i // 4 + 1) if i % 4 == 0 else "" for i in range(steps)]
    )
    for i in range(0, steps + 1, 4):
        axes.axvline(i - 0.5, color=FOREGROUND, alpha=0.35, lw=1.0)
    axes.set_title(f"Drum pattern — {drums.groove_name}", loc="left")
    axes.set_xlabel("step (one bar)")
    return figure


def originality_chart(report, *, width: float = 6.4):
    """Similarity per dimension as a horizontal bar chart."""
    plt = _setup()
    if not report or not report.dimension_peaks:
        return None

    figure, axes = plt.subplots(figsize=(width, 3.0))
    names = list(report.dimension_peaks)
    values = [report.dimension_peaks[n] * 100 for n in names]
    order = np.argsort(values)
    names = [names[i] for i in order]
    values = [values[i] for i in order]

    # Colour by how much weight the dimension actually carries.
    weights = {"acoustic": ACCENT_2, "melodic": "#e08a5a", "timbral": ACCENT_4,
               "harmonic": ACCENT, "rhythmic": ACCENT_3, "structural": MUTED}
    colours = [weights.get(n, MUTED) for n in names]

    axes.barh(names, values, color=colours, alpha=0.9)
    for index, value in enumerate(values):
        axes.text(value + 1.5, index, f"{value:.0f}%", va="center", fontsize=8, color=FOREGROUND)
    axes.set_xlim(0, 105)
    axes.set_xlabel("peak similarity vs reference library (%)")
    axes.set_title(
        f"Originality {report.originality_score * 100:.0f}%  ·  {report.verdict}", loc="left"
    )
    axes.grid(axis="x", alpha=0.2)
    return figure


def sidechain_chart(analysis: TrackAnalysis, *, width: float = 5.4):
    """The averaged ducking envelope — what the pumping actually looks like."""
    plt = _setup()
    if not analysis.mix or not analysis.mix.sidechain:
        return None

    figure, axes = plt.subplots(figsize=(width, 2.6))
    plotted = 0
    for index, link in enumerate(analysis.mix.sidechain[:3]):
        shape = link.get("shape") or []
        if not shape:
            continue
        times = np.linspace(0, 0.55, len(shape)) * 1000
        axes.plot(
            times, shape, color=SERIES[index % len(SERIES)], lw=1.7,
            label=f"{link['target']} ({link['depth_db']:.0f} dB, "
                  f"{link['release_ms']:.0f} ms)",
        )
        plotted += 1
    if not plotted:
        import matplotlib.pyplot as plt_module

        plt_module.close(figure)
        return None

    axes.axhline(0, color=MUTED, lw=0.8, ls=":")
    axes.set_xlabel("milliseconds after the kick")
    axes.set_ylabel("gain change (dB)")
    axes.set_title("Sidechain ducking envelope", loc="left")
    axes.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=FOREGROUND)
    axes.grid(alpha=0.2)
    return figure


def piano_roll_chart(analysis: TrackAnalysis, *, width: float = 11.0, max_seconds: float = 60.0):
    """Transcribed notes as a piano roll, one colour per part."""
    plt = _setup()
    if not analysis.parts:
        return None

    figure, axes = plt.subplots(figsize=(width, 3.2))
    plotted = 0
    for index, (name, part) in enumerate(analysis.parts.items()):
        if not part.notes:
            continue
        colour = SERIES[index % len(SERIES)]
        for note in part.notes:
            if note.start > max_seconds:
                break
            axes.add_patch(
                plt.Rectangle(
                    (note.start, note.pitch - 0.42),
                    max(note.duration, 0.02), 0.84,
                    color=colour, alpha=0.55 + 0.45 * min(note.velocity / 127, 1.0), lw=0,
                )
            )
            plotted += 1
        axes.plot([], [], color=colour, lw=6, label=f"{name} ({part.role})")

    if not plotted:
        import matplotlib.pyplot as plt_module

        plt_module.close(figure)
        return None

    pitches = [n.pitch for p in analysis.parts.values() for n in p.notes]
    axes.set_xlim(0, min(max_seconds, analysis.duration))
    axes.set_ylim(min(pitches) - 2, max(pitches) + 2)
    axes.set_xlabel("time (s)")
    axes.set_ylabel("MIDI pitch")
    axes.set_title(f"Transcribed parts (first {int(max_seconds)} s)", loc="left")
    axes.legend(fontsize=7, ncol=3, facecolor=PANEL, edgecolor=GRID, labelcolor=FOREGROUND)
    axes.grid(alpha=0.15)
    return figure


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

_CHART_BUILDERS = (
    ("arrangement", arrangement_chart, False),
    ("energy_loudness", energy_and_loudness_chart, False),
    ("piano_roll", piano_roll_chart, False),
    ("drum_pattern", drum_pattern_chart, False),
    ("spectrum", spectrum_chart, True),
    ("band_balance", band_balance_chart, False),
    ("key_wheel", key_wheel_chart, False),
    ("sidechain", sidechain_chart, False),
)


def build_all(
    analysis: TrackAnalysis,
    *,
    audio: np.ndarray | None = None,
    sr: int = 44100,
    originality=None,
    as_bytes: bool = False,
) -> dict[str, Any]:
    """Render every applicable chart. Returns ``{name: data_uri_or_png_bytes}``."""
    charts: dict[str, Any] = {}
    convert = _to_png if as_bytes else _to_data_uri

    for name, builder, needs_audio in _CHART_BUILDERS:
        try:
            figure = (
                builder(analysis, audio, sr) if needs_audio else builder(analysis)
            )
            if figure is not None:
                charts[name] = convert(figure)
        except Exception as exc:
            log.warning("chart '%s' failed: %s", name, exc)

    if originality is not None:
        try:
            figure = originality_chart(originality)
            if figure is not None:
                charts["originality"] = convert(figure)
        except Exception as exc:
            log.warning("originality chart failed: %s", exc)

    log.info("rendered %d charts", len(charts))
    return charts
