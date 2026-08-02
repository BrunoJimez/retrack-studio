"""Logging configuration.

Two sinks: a human-friendly console (Rich when available) and a rotating file
in the user's log directory. Third-party libraries that like to shout — numba,
matplotlib, torch — are turned down to WARNING.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path

_NOISY_LOGGERS = (
    "numba",
    "matplotlib",
    "matplotlib.font_manager",
    "PIL",
    "torch",
    "torchaudio",
    "urllib3",
    "filelock",
    "asyncio",
    "music21",
    "h5py",
    "tensorflow",
    "absl",
)

_CONFIGURED = False


def setup_logging(
    level: int | str = logging.INFO,
    log_file: Path | None = None,
    *,
    quiet_console: bool = False,
) -> logging.Logger:
    """Install handlers on the root logger. Idempotent.

    ``RETRACK_LOG_LEVEL`` in the environment overrides *level*, which makes it
    easy to debug the GUI without editing code.
    """
    global _CONFIGURED

    env_level = os.environ.get("RETRACK_LOG_LEVEL")
    if env_level:
        level = env_level.upper()
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger()
    if _CONFIGURED:
        root.setLevel(level)
        return logging.getLogger("retrack")

    root.setLevel(logging.DEBUG)  # handlers do the filtering
    for handler in list(root.handlers):
        root.removeHandler(handler)

    # ---- console -----------------------------------------------------------
    console_handler: logging.Handler
    try:
        from rich.logging import RichHandler

        console_handler = RichHandler(
            rich_tracebacks=True,
            show_path=False,
            markup=False,
            omit_repeated_times=False,
        )
        console_handler.setFormatter(logging.Formatter("%(message)s", datefmt="%H:%M:%S"))
    except Exception:  # pragma: no cover - rich is a core dep but be safe
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
        )
    console_handler.setLevel(logging.CRITICAL + 1 if quiet_console else level)
    root.addHandler(console_handler)

    # ---- rotating file -----------------------------------------------------
    if log_file is None:
        from retrack.config import get_settings

        log_file = get_settings().paths.logs / "retrack.log"
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=4_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s:%(lineno)d  %(message)s"
            )
        )
        root.addHandler(file_handler)
    except OSError:
        # A read-only install directory must not prevent the app from starting.
        pass

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    _CONFIGURED = True
    return logging.getLogger("retrack")


def get_logger(name: str) -> logging.Logger:
    """``get_logger(__name__)`` from anywhere in the package."""
    if not name.startswith("retrack"):
        name = f"retrack.{name}"
    return logging.getLogger(name)
