"""Report generation: HTML, PDF, Markdown and JSON from one assembled context.

All four formats are driven from a single context dictionary, so they cannot
drift apart. HTML is the primary format — self-contained, with every chart
embedded as a data URI, so a single file can be emailed or archived and will
still render years later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from retrack.analysis.features import TrackAnalysis
from retrack.logging_setup import get_logger
from retrack.reports import charts as charts_module
from retrack.reports.i18n import strings
from retrack.system import deps
from retrack.version import __version__

log = get_logger(__name__)


def format_time(seconds: float) -> str:
    """``m:ss.d``, rounded before splitting so 59.97 never renders as 0:60.0."""
    tenths = int(round(float(seconds) * 10))
    minutes, rest = divmod(max(tenths, 0), 600)
    whole, fraction = divmod(rest, 10)
    return f"{minutes}:{whole:02d}.{fraction}"


@dataclass(slots=True)
class ReportBundle:
    """Everything a report can contain. Optional pieces may be ``None``."""

    analysis: TrackAnalysis
    project: Any = None
    recipe: Any = None
    advice: Any = None
    originality: Any = None
    audio: np.ndarray | None = None
    sr: int = 44100
    language: str = "en"
    charts: dict[str, Any] = field(default_factory=dict)
    score_file: str | None = None

    def build_charts(self, *, as_bytes: bool = False) -> dict[str, Any]:
        self.charts = charts_module.build_all(
            self.analysis,
            audio=self.audio,
            sr=self.sr,
            originality=self.originality,
            as_bytes=as_bytes,
        )
        return self.charts

    def context(self) -> dict[str, Any]:
        """The template context, shared by every output format."""
        analysis = self.analysis
        from retrack.analysis.score import chord_chart, drum_tab, lead_sheet

        timings = sorted(
            ((k, v) for k, v in analysis.timings.items() if k != "total"),
            key=lambda item: -item[1],
        )[:12]

        return {
            "a": analysis,
            "t": strings(self.language),
            "lang": "pt-BR" if self.language.startswith("pt") else "en",
            "version": __version__,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "duration_text": format_time(analysis.duration),
            "fmt_time": format_time,
            "rhythm": analysis.rhythm,
            "tonal": analysis.tonal,
            "structure": analysis.structure,
            "drums": analysis.drums,
            "mix": analysis.mix,
            "lyrics": analysis.lyrics,
            "stems": analysis.stems,
            "sound_design": analysis.sound_design,
            "loudness": (
                _AttrDict(analysis.mix.loudness)
                if analysis.mix and analysis.mix.loudness
                else None
            ),
            "rhythm_confidence": (
                analysis.rhythm.bpm.confidence_label if analysis.rhythm else "unknown"
            ),
            "backends": analysis.backends,
            "timings": timings,
            "charts": self.charts,
            "chord_chart": chord_chart(analysis) if analysis.tonal else "",
            "drum_tab": drum_tab(analysis) if analysis.drums else "",
            "score_text": lead_sheet(analysis) if analysis.parts or analysis.tonal else "",
            "score_file": self.score_file,
            "project": self.project,
            "recipe": self.recipe,
            "advice": self.advice,
            "originality": self.originality,
        }


class _AttrDict(dict):
    """Dict with attribute access, so templates can write ``loudness.integrated_lufs``."""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------


def render_html(bundle: ReportBundle) -> str:
    """Render the self-contained HTML report."""
    if not bundle.charts:
        bundle.build_charts()

    template_path = Path(__file__).parent / "templates" / "report.html.j2"
    try:
        from jinja2 import Environment, FileSystemLoader, select_autoescape

        environment = Environment(
            loader=FileSystemLoader(str(template_path.parent)),
            autoescape=select_autoescape(["html"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        template = environment.get_template(template_path.name)
        return template.render(**bundle.context())
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "HTML reports need Jinja2. Install it with: pip install jinja2"
        ) from exc


def export_html(bundle: ReportBundle, path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.suffix.lower() not in (".html", ".htm"):
        path = path.with_suffix(".html")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(bundle), encoding="utf-8")
    log.info("wrote HTML report: %s (%.0f KB)", path, path.stat().st_size / 1024)
    return path


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def render_markdown(bundle: ReportBundle) -> str:
    """Plain Markdown — good for a repository, a wiki or a pull request."""
    analysis = bundle.analysis
    t = strings(bundle.language)
    out: list[str] = []

    out.append(f"# {analysis.display_name}")
    out.append("")
    out.append(f"*{t['subtitle']} · RETRACK Studio {__version__}*")
    out.append("")
    out.append(f"**{analysis.headline()}**")
    out.append("")

    if analysis.warnings:
        out.append(f"> **{t['warnings']}**")
        for warning in analysis.warnings:
            out.append(f"> - {warning}")
        out.append("")

    out.append(f"## {t['overview']}")
    out.append("")
    out.append("| | |")
    out.append("|---|---|")
    out.append(f"| {t['tempo']} | {analysis.bpm:.2f} BPM |")
    out.append(f"| {t['key']} | {analysis.key_name} (Camelot {analysis.camelot}) |")
    out.append(f"| {t['duration']} | {format_time(analysis.duration)} |")
    if analysis.rhythm:
        out.append(f"| {t['meter']} | {analysis.rhythm.time_signature} |")
        out.append(f"| {t['swing']} | {analysis.rhythm.swing_ratio:.3f} |")
    if analysis.mix and analysis.mix.loudness:
        out.append(
            f"| {t['loudness']} | {analysis.mix.loudness.get('integrated_lufs', 0):.1f} LUFS |"
        )
    if analysis.genre:
        out.append(
            f"| {t['genre']} | "
            + ", ".join(f"{n} ({p:.0%})" for n, p in analysis.genre[:3])
            + " |"
        )
    out.append("")

    if analysis.structure:
        out.append(f"## {t['arrangement']}")
        out.append("")
        out.append(f"**{t['form']}:** {analysis.structure.form}")
        out.append("")
        out.append(f"| # | {t['section']} | {t['bars']} | {t['start']} | {t['energy']} |")
        out.append("|---|---|---|---|---|")
        for index, segment in enumerate(analysis.structure.segments, start=1):
            out.append(
                f"| {index} | {segment.label} | {segment.start_bar}"
                f"{f'–{segment.start_bar + segment.bar_length - 1}' if segment.bar_length else ''}"
                f" | {format_time(segment.start)} | {segment.energy:.0%} |"
            )
        out.append("")

    if analysis.tonal and analysis.tonal.chords:
        out.append(f"## {t['harmony']}")
        out.append("")
        out.append(
            f"`{' | '.join(analysis.tonal.chord_progression_labels(8))}`  "
        )
        out.append(f"`{' | '.join(analysis.tonal.roman_numerals()[:8])}`")
        out.append("")

    if analysis.drums and analysis.drums.patterns:
        from retrack.analysis.score import drum_tab

        out.append(f"## {t['rhythm']}")
        out.append("")
        out.append("```")
        out.append(drum_tab(analysis))
        out.append("```")
        out.append("")

    for guess in analysis.sound_design:
        out.append(f"### {t['sound_design']}: {guess.stem}")
        out.append("")
        out.append(f"*{guess.synthesis_type}* (confidence {guess.confidence:.0%})")
        out.append("")
        out.append("```")
        out.append(guess.recipe)
        out.append("```")
        out.append("")

    if analysis.lyrics and not analysis.lyrics.is_instrumental:
        out.append(f"## {t['lyrics']}")
        out.append("")
        for line in analysis.lyrics.lines:
            out.append(f"`{format_time(line.start)}`  {line.text}  ")
        out.append("")

    if bundle.originality:
        stats = bundle.originality.statistics()
        out.append(f"## {t['authorship']}")
        out.append("")
        out.append(f"> {t['legal_body']}")
        out.append("")
        out.append(f"- **{t['originality']}:** {stats['originality_pct']:.1f}%")
        out.append(f"- **{t['verdict']}:** {stats['verdict']}")
        out.append(f"- **{t['vs_library']}:** {stats['library_size']}")
        out.append("")
        for finding in bundle.originality.findings[:10]:
            out.append(
                f"- `{finding.severity}` **{finding.kind}** {finding.score:.0%} — "
                f"{finding.reference_name}: {finding.description}"
            )
        out.append("")

    if bundle.recipe:
        out.append(f"## {t['how_to_build']}")
        out.append("")
        out.append(bundle.recipe.summary)
        out.append("")
        for step in bundle.recipe.steps:
            out.append(f"### {step.index}. {step.title}")
            out.append("")
            out.append(f"*{step.category} · {step.difficulty} · ~{step.estimated_minutes} min*")
            out.append("")
            out.append(step.explanation)
            out.append("")
            for instruction in step.instructions:
                out.append(f"- {instruction}")
            out.append("")

    if bundle.advice:
        out.append(f"## {t['advice']}")
        out.append("")
        if bundle.advice.prose:
            out.append(bundle.advice.prose)
            out.append("")
        for insight in bundle.advice.insights:
            marker = {"problem": "!!", "warning": "!", "tip": ">"}.get(insight.severity, "-")
            out.append(f"**{marker} {insight.title}**  ")
            out.append(f"{insight.observation}  ")
            if insight.why:
                out.append(f"*{insight.why}*  ")
            if insight.action:
                out.append(f"→ {insight.action}  ")
            out.append("")

    out.append(f"## {t['method']}")
    out.append("")
    for stage, backend in analysis.backends.items():
        out.append(f"- `{stage}`: {backend}")
    out.append("")
    out.append(f"> {t['honesty_body']}")
    out.append("")
    return "\n".join(out)


def export_markdown(bundle: ReportBundle, path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.suffix.lower() != ".md":
        path = path.with_suffix(".md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(bundle), encoding="utf-8")
    log.info("wrote Markdown report: %s", path)
    return path


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def export_json_report(bundle: ReportBundle, path: str | Path) -> Path:
    """Machine-readable form of everything in the report."""
    path = Path(path).expanduser()
    if path.suffix.lower() != ".json":
        path = path.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "generator": f"RETRACK Studio {__version__}",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "analysis": bundle.analysis.to_dict(),
    }
    if bundle.project is not None:
        payload["project"] = bundle.project.to_dict()
    if bundle.recipe is not None:
        payload["recipe"] = bundle.recipe.to_dict()
    if bundle.advice is not None:
        payload["advice"] = bundle.advice.to_dict()
    if bundle.originality is not None:
        payload["originality"] = bundle.originality.to_dict()

    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("wrote JSON report: %s (%.0f KB)", path, path.stat().st_size / 1024)
    return path


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


def export_pdf(bundle: ReportBundle, path: str | Path) -> Path:
    """Render a PDF with ReportLab."""
    if not deps.has("reportlab"):
        raise RuntimeError(
            "PDF export needs ReportLab.\n"
            '  Install with: pip install -e ".[reports]"\n'
            "  Or generate the HTML report and print it to PDF from your browser."
        )

    import io

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        HRFlowable,
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    path = Path(path).expanduser()
    if path.suffix.lower() != ".pdf":
        path = path.with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)

    # PDF wants raw PNG bytes, not data URIs.
    png_charts = charts_module.build_all(
        bundle.analysis, audio=bundle.audio, sr=bundle.sr,
        originality=bundle.originality, as_bytes=True,
    )

    analysis = bundle.analysis
    t = strings(bundle.language)

    base = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RTitle", parent=base["Title"], fontSize=20, spaceAfter=2, alignment=TA_LEFT,
        textColor=colors.HexColor("#14161a"),
    )
    subtitle_style = ParagraphStyle(
        "RSub", parent=base["Normal"], fontSize=9, textColor=colors.HexColor("#6a707a"),
        spaceAfter=10,
    )
    heading_style = ParagraphStyle(
        "RH2", parent=base["Heading2"], fontSize=13, spaceBefore=14, spaceAfter=5,
        textColor=colors.HexColor("#1c4f8a"),
    )
    sub_heading_style = ParagraphStyle(
        "RH3", parent=base["Heading3"], fontSize=10.5, spaceBefore=9, spaceAfter=3,
        textColor=colors.HexColor("#3a3f48"),
    )
    body_style = ParagraphStyle(
        "RBody", parent=base["Normal"], fontSize=9.2, leading=13.2, spaceAfter=5,
    )
    small_style = ParagraphStyle(
        "RSmall", parent=body_style, fontSize=8, textColor=colors.HexColor("#6a707a"),
    )
    mono_style = ParagraphStyle(
        "RMono", parent=body_style, fontName="Courier", fontSize=7.6, leading=10,
    )

    def escape(text: str) -> str:
        return (
            str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )

    story: list[Any] = []
    story.append(Paragraph(escape(analysis.display_name), title_style))
    story.append(
        Paragraph(
            f"{t['subtitle']} · RETRACK Studio {__version__} · "
            f"{datetime.now():%Y-%m-%d %H:%M}",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", color=colors.HexColor("#d0d5dd")))
    story.append(Spacer(1, 7))

    # ---- summary table ----------------------------------------------------
    rows = [
        [t["tempo"], f"{analysis.bpm:.2f} BPM"],
        [t["key"], f"{analysis.key_name}  (Camelot {analysis.camelot})"],
        [t["duration"], format_time(analysis.duration)],
    ]
    if analysis.rhythm:
        rows.append([t["meter"], str(analysis.rhythm.time_signature)])
        rows.append([t["swing"], f"{analysis.rhythm.swing_ratio:.3f}"])
        rows.append([t["grid_dev"], f"{analysis.rhythm.groove_deviation_ms:.1f} ms"])
    if analysis.mix and analysis.mix.loudness:
        loudness = analysis.mix.loudness
        rows.append([t["loudness"], f"{loudness.get('integrated_lufs', 0):.1f} LUFS "
                                    f"(LRA {loudness.get('loudness_range_lu', 0):.1f})"])
        rows.append(["True peak", f"{loudness.get('true_peak_dbtp', 0):.2f} dBTP"])
    if analysis.drums:
        rows.append([t["groove"], analysis.drums.groove_name])
    if analysis.genre:
        rows.append([t["genre"], ", ".join(f"{n} ({p:.0%})" for n, p in analysis.genre[:3])])
    if bundle.originality:
        stats = bundle.originality.statistics()
        rows.append(
            [t["originality"], f"{stats['originality_pct']:.1f}%  ({stats['verdict']})"]
        )

    table = Table([[Paragraph(f"<b>{escape(k)}</b>", body_style),
                    Paragraph(escape(v), body_style)] for k, v in rows],
                  colWidths=[42 * mm, 118 * mm])
    table.setStyle(
        TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, -2), 0.3, colors.HexColor("#e0e4ea")),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    story.append(table)

    if analysis.warnings:
        story.append(Spacer(1, 8))
        story.append(Paragraph(f"<b>{escape(t['warnings'])}</b>", sub_heading_style))
        for warning in analysis.warnings:
            story.append(Paragraph(f"• {escape(warning)}", small_style))

    def add_chart(key: str, caption: str, width_mm: float = 165) -> None:
        data = png_charts.get(key)
        if not data:
            return
        try:
            from PIL import Image as PILImage

            with PILImage.open(io.BytesIO(data)) as image:
                ratio = image.height / image.width
        except Exception:
            ratio = 0.32
        story.append(Spacer(1, 7))
        story.append(
            Image(io.BytesIO(data), width=width_mm * mm, height=width_mm * ratio * mm)
        )
        story.append(Paragraph(escape(caption), small_style))

    # ---- arrangement ------------------------------------------------------
    story.append(Paragraph(escape(t["arrangement"]), heading_style))
    if analysis.structure:
        story.append(Paragraph(escape(analysis.structure.form), body_style))
        add_chart("arrangement", t["fig_arrangement"])
        section_rows = [[
            Paragraph(f"<b>{escape(x)}</b>", small_style)
            for x in ("#", t["section"], t["bars"], t["start"], t["energy"], t["repeat_of"])
        ]]
        for index, segment in enumerate(analysis.structure.segments, start=1):
            section_rows.append([
                Paragraph(str(index), small_style),
                Paragraph(escape(segment.label), small_style),
                Paragraph(
                    f"{segment.start_bar}"
                    + (f"–{segment.start_bar + segment.bar_length - 1}"
                       if segment.bar_length else ""),
                    small_style,
                ),
                Paragraph(format_time(segment.start), small_style),
                Paragraph(f"{segment.energy:.0%}", small_style),
                Paragraph(segment.cluster, small_style),
            ])
        section_table = Table(section_rows, colWidths=[10 * mm, 38 * mm, 24 * mm,
                                                       22 * mm, 20 * mm, 18 * mm])
        section_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef1f5")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#dde1e8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ])
        )
        story.append(Spacer(1, 5))
        story.append(section_table)

    add_chart("energy_loudness", t["fig_energy"])
    story.append(PageBreak())

    # ---- harmony and rhythm ----------------------------------------------
    story.append(Paragraph(escape(t["harmony"]), heading_style))
    if analysis.tonal:
        story.append(
            Paragraph(
                f"<b>{escape(analysis.tonal.key_name)}</b> · {escape(analysis.tonal.mode_name)} · "
                f"Camelot {escape(analysis.tonal.camelot)} · "
                f"{escape(t['compatible'])}: "
                f"{escape(', '.join(analysis.tonal.compatible_camelot()[1:]))}",
                body_style,
            )
        )
        if analysis.tonal.chords:
            story.append(
                Paragraph(
                    escape(" | ".join(analysis.tonal.chord_progression_labels(8))), mono_style
                )
            )
            story.append(
                Paragraph(escape(" | ".join(analysis.tonal.roman_numerals()[:8])), mono_style)
            )
        add_chart("key_wheel", t["fig_key"], width_mm=95)

    story.append(Paragraph(escape(t["rhythm"]), heading_style))
    add_chart("drum_pattern", t["fig_drums"])
    if analysis.drums:
        from retrack.analysis.score import drum_tab as make_drum_tab

        for line in make_drum_tab(analysis).split("\n"):
            story.append(Paragraph(escape(line).replace(" ", "&nbsp;"), mono_style))

    add_chart("piano_roll", t["fig_piano_roll"])
    story.append(PageBreak())

    # ---- mix --------------------------------------------------------------
    story.append(Paragraph(escape(t["mix"]), heading_style))
    add_chart("spectrum", t["fig_spectrum"], width_mm=120)
    add_chart("band_balance", t["fig_bands"], width_mm=120)
    if analysis.mix:
        if analysis.mix.sidechain:
            story.append(Paragraph(escape(t["sidechain"]), sub_heading_style))
            for link in analysis.mix.sidechain:
                story.append(
                    Paragraph(
                        f"{escape(link['source'])} → {escape(link['target'])}: "
                        f"{link['depth_db']:.1f} dB, release {link['release_ms']:.0f} ms "
                        f"({link['confidence']:.0%} confidence)",
                        body_style,
                    )
                )
            add_chart("sidechain", t["fig_sidechain"], width_mm=120)
        if analysis.mix.master_chain:
            story.append(Paragraph(escape(t["master_chain"]), sub_heading_style))
            for index, device in enumerate(analysis.mix.master_chain, start=1):
                story.append(
                    Paragraph(
                        f"<b>{index}. {escape(device.name)}</b> "
                        f"({device.confidence:.0%}) — {escape(device.evidence)}",
                        body_style,
                    )
                )

    # ---- sound design -----------------------------------------------------
    if analysis.sound_design:
        story.append(PageBreak())
        story.append(Paragraph(escape(t["sound_design"]), heading_style))
        story.append(Paragraph(escape(t["sound_caveat"]), small_style))
        for guess in analysis.sound_design:
            story.append(
                Paragraph(
                    f"<b>{escape(guess.stem)}</b> — {escape(guess.synthesis_type)} "
                    f"({guess.confidence:.0%})",
                    sub_heading_style,
                )
            )
            for line in guess.recipe.split("\n"):
                story.append(Paragraph(escape(line), body_style))

    # ---- lyrics -----------------------------------------------------------
    if analysis.lyrics and not analysis.lyrics.is_instrumental:
        story.append(PageBreak())
        story.append(Paragraph(escape(t["lyrics"]), heading_style))
        story.append(
            Paragraph(
                f"{escape(t['lyrics_note'])} {escape(analysis.lyrics.model)} · "
                f"{escape(t['language'])}: {escape(analysis.lyrics.language)}",
                small_style,
            )
        )
        for line in analysis.lyrics.lines:
            story.append(
                Paragraph(
                    f"<font color='#8b9099'>{format_time(line.start)}</font>&nbsp;&nbsp;"
                    f"{escape(line.text)}",
                    body_style,
                )
            )

    # ---- authorship -------------------------------------------------------
    if bundle.originality:
        story.append(PageBreak())
        story.append(Paragraph(escape(t["authorship"]), heading_style))
        story.append(
            Paragraph(f"<b>{escape(t['legal_heading'])}</b> {escape(t['legal_body'])}", small_style)
        )
        stats = bundle.originality.statistics()
        story.append(Spacer(1, 6))
        story.append(
            Paragraph(
                f"<b>{escape(t['originality'])}: {stats['originality_pct']:.1f}%</b> · "
                f"{escape(t['derived'])}: {stats['derived_pct']:.1f}% · "
                f"{escape(t['verdict'])}: {escape(stats['verdict'])} · "
                f"{escape(t['vs_library'])} {stats['library_size']}",
                body_style,
            )
        )
        add_chart("originality", t["fig_originality"], width_mm=125)
        for finding in bundle.originality.findings[:14]:
            story.append(
                Paragraph(
                    f"<b>[{escape(finding.severity)}] {escape(finding.kind)} "
                    f"{finding.score:.0%}</b> — {escape(finding.reference_name)}",
                    body_style,
                )
            )
            story.append(Paragraph(escape(finding.description), small_style))
        story.append(Spacer(1, 5))
        story.append(Paragraph(escape(stats["scope_note"]), small_style))

    # ---- recipe -----------------------------------------------------------
    if bundle.recipe:
        story.append(PageBreak())
        story.append(Paragraph(escape(t["how_to_build"]), heading_style))
        story.append(Paragraph(escape(bundle.recipe.summary), body_style))
        for step in bundle.recipe.steps:
            story.append(
                Paragraph(
                    f"<b>{step.index}. {escape(step.title)}</b> "
                    f"<font size=7 color='#6a707a'>[{escape(step.category)} · "
                    f"{escape(step.difficulty)} · ~{step.estimated_minutes} min]</font>",
                    sub_heading_style,
                )
            )
            story.append(Paragraph(escape(step.explanation), body_style))
            for instruction in step.instructions:
                story.append(Paragraph(f"• {escape(instruction)}", small_style))

    # ---- advice -----------------------------------------------------------
    if bundle.advice:
        story.append(PageBreak())
        story.append(Paragraph(escape(t["advice"]), heading_style))
        if bundle.advice.prose:
            for paragraph in bundle.advice.prose.split("\n\n"):
                story.append(Paragraph(escape(paragraph), body_style))
        for insight in bundle.advice.insights:
            story.append(
                Paragraph(
                    f"<b>{escape(insight.title)}</b> "
                    f"<font size=7 color='#6a707a'>({insight.category} · "
                    f"{insight.confidence:.0%})</font>",
                    sub_heading_style,
                )
            )
            story.append(Paragraph(escape(insight.observation), body_style))
            if insight.why:
                story.append(Paragraph(f"<i>{escape(insight.why)}</i>", small_style))
            if insight.action:
                story.append(Paragraph(f"→ {escape(insight.action)}", small_style))

    # ---- method -----------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph(escape(t["method"]), heading_style))
    for stage, backend in analysis.backends.items():
        story.append(Paragraph(f"<b>{escape(stage)}</b>: {escape(backend)}", small_style))
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"<b>{escape(t['honesty_heading'])}</b>", sub_heading_style))
    story.append(Paragraph(escape(t["honesty_body"]), body_style))

    def _footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#8b9099"))
        canvas.drawString(18 * mm, 12 * mm, f"RETRACK Studio {__version__} — {t['footer']}")
        canvas.drawRightString(192 * mm, 12 * mm, f"{document.page}")
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(path), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
        title=f"{analysis.display_name} — {t['report_title']}",
        author=f"RETRACK Studio {__version__}",
    )
    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    log.info("wrote PDF report: %s (%.0f KB)", path, path.stat().st_size / 1024)
    return path
