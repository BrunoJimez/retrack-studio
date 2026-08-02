"""RETRACK's own JSON formats.

Lossless, human-readable, and the interchange format between the analysis, the
UI and the reports. If you want to build something on top of RETRACK, this is
the format to read.
"""

from __future__ import annotations

import json
from pathlib import Path

from retrack.logging_setup import get_logger
from retrack.reverse.model import Project

log = get_logger(__name__)


def export_json(project: Project, path: str | Path, *, analysis=None, **kwargs) -> Path:
    """Write the full project (optionally with its source analysis) as JSON."""
    path = Path(path).expanduser()
    if path.suffix.lower() != ".json":
        path = path.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)

    from retrack.version import __version__

    payload = {
        "generator": f"RETRACK Studio {__version__}",
        "project": project.to_dict(),
    }
    if analysis is not None:
        payload["analysis"] = analysis.to_dict()

    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("exported JSON project: %s (%.0f KB)", path, path.stat().st_size / 1024)
    return path


def export_recipe_json(project: Project, path: str | Path, *, recipe=None, **kwargs) -> Path:
    """Write the build recipe — what the learn view and the tutorials consume."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)

    if recipe is None:
        raise ValueError("export_recipe_json needs recipe=<Recipe>")

    from retrack.version import __version__

    payload = {
        "generator": f"RETRACK Studio {__version__}",
        "recipe": recipe.to_dict(),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("exported recipe: %s (%d steps)", path, len(recipe.steps))
    return path


def load_json_project(path: str | Path) -> dict:
    """Read back a project written by :func:`export_json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
