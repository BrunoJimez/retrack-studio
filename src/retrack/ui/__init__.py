"""The graphical console.

Built on PySide6 (Qt for Python, LGPL). Importing this package pulls in Qt, so
everything else in RETRACK avoids importing from here — the CLI and the
analysis library work with no GUI stack installed at all.
"""

__all__ = ["main"]


def main(argv=None) -> int:
    """Launch the console. Imported lazily so ``import retrack.ui`` stays cheap."""
    from retrack.ui.app import main as _main

    return _main(argv)
