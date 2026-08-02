"""GUI entry point."""

from __future__ import annotations

import sys

from retrack.logging_setup import get_logger, setup_logging

log = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Launch the console. Returns a process exit code."""
    setup_logging()

    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
    except ModuleNotFoundError:
        print(
            "The graphical console needs PySide6.\n"
            '  Install with: pip install -e ".[gui]"\n'
            "\n"
            "Everything else works from the command line:\n"
            "  retrack analyze <file>     analyse a track\n"
            "  retrack report  <file>     full HTML/PDF report\n"
            "  retrack learn   <file>     step-by-step build guide\n"
            "  retrack export  <file>     MIDI / DAWproject / rekordbox\n",
            file=sys.stderr,
        )
        return 2

    from retrack.config import get_settings
    from retrack.system.deps import probe_capabilities

    settings = get_settings()
    problems = settings.validate()
    for problem in problems:
        log.warning("settings: %s", problem)

    missing = probe_capabilities().missing_required
    if missing:
        print(
            "Missing required components: "
            + ", ".join(c.label for c in missing)
            + "\n  Install with: pip install -e .",
            file=sys.stderr,
        )
        return 3

    # Qt reads these before the QApplication exists.
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts, True)

    application = QApplication(argv if argv is not None else sys.argv)
    application.setApplicationName("RETRACK Studio")
    application.setOrganizationName("RETRACK")
    application.setStyle("Fusion")

    font = QFont()
    font.setStyleHint(QFont.SansSerif)
    application.setFont(font)

    from retrack.ui.main_window import MainWindow

    window = MainWindow()
    window.show()

    log.info("console ready")
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
