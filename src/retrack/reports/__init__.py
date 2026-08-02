"""Report generation in HTML, PDF, Markdown and JSON."""

from __future__ import annotations

from pathlib import Path

from retrack.reports.builder import (
    ReportBundle,
    export_html,
    export_json_report,
    export_markdown,
    export_pdf,
    format_time,
    render_html,
    render_markdown,
)

#: ``format -> (label, extension, callable)``
REPORT_FORMATS = {
    "html": ("Self-contained HTML report", ".html", export_html),
    "pdf": ("PDF report", ".pdf", export_pdf),
    "markdown": ("Markdown report", ".md", export_markdown),
    "json": ("Machine-readable JSON", ".json", export_json_report),
}

__all__ = [
    "REPORT_FORMATS",
    "ReportBundle",
    "export_all",
    "export_html",
    "export_json_report",
    "export_markdown",
    "export_pdf",
    "format_time",
    "render_html",
    "render_markdown",
]


def export_all(
    bundle: ReportBundle,
    directory: str | Path,
    *,
    stem: str | None = None,
    formats: tuple[str, ...] = ("html", "markdown", "json"),
) -> dict[str, Path]:
    """Write several formats at once. A failing format never blocks the others."""
    from retrack.logging_setup import get_logger

    log = get_logger(__name__)

    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    name = stem or _safe_stem(bundle.analysis.display_name)

    # Charts are the expensive part; build once and reuse across formats.
    if "html" in formats or "markdown" in formats:
        bundle.build_charts()

    written: dict[str, Path] = {}
    for key in formats:
        entry = REPORT_FORMATS.get(key)
        if entry is None:
            log.warning("unknown report format: %s", key)
            continue
        _label, extension, function = entry
        try:
            written[key] = function(bundle, directory / f"{name}{extension}")
        except Exception as exc:
            log.warning("could not write the %s report: %s", key, exc)
    return written


def _safe_stem(name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in " -_." else "_" for c in name).strip()
    return (cleaned or "report")[:80]
