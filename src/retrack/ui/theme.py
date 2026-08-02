"""Visual theme.

Dark by default and by intention: this program is used in studios and in
clubs, where a bright interface is genuinely painful and also ruins your dark
adaptation right when you need to read a cue point.

``stage`` is a distinct mode, not just a bigger font — larger hit targets,
higher contrast, and the non-essential chrome removed, for reading at arm's
length on a dark stage.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Palette:
    name: str
    bg: str
    panel: str
    panel_alt: str
    line: str
    fg: str
    muted: str
    accent: str
    accent_alt: str
    good: str
    warn: str
    bad: str
    #: Colours cycled for series, stems and decks.
    series: tuple[str, ...] = ()


MIDNIGHT = Palette(
    name="midnight",
    bg="#101216", panel="#181b21", panel_alt="#1f232b", line="#2a2f38",
    fg="#e8e6e3", muted="#8b9099",
    accent="#5a9de0", accent_alt="#9d7ae0",
    good="#6ad0c0", warn="#c8a45a", bad="#e06c5a",
    series=("#5a9de0", "#e06c5a", "#6ad0c0", "#c8a45a", "#9d7ae0", "#d05a9d", "#8ad05a"),
)

GRAPHITE = Palette(
    name="graphite",
    bg="#1a1a1c", panel="#232326", panel_alt="#2b2b30", line="#38383e",
    fg="#e4e4e6", muted="#909096",
    accent="#7aa7d8", accent_alt="#b09ad8",
    good="#7ac8b8", warn="#d0ac68", bad="#d87a68",
    series=("#7aa7d8", "#d87a68", "#7ac8b8", "#d0ac68", "#b09ad8", "#d878a8", "#9ac878"),
)

HIGHVIS = Palette(
    name="highvis",
    bg="#000000", panel="#0c0c0c", panel_alt="#161616", line="#3a3a3a",
    fg="#ffffff", muted="#a8a8a8",
    accent="#00d0ff", accent_alt="#ff00d0",
    good="#00ff90", warn="#ffd000", bad="#ff3030",
    series=("#00d0ff", "#ff5030", "#00ff90", "#ffd000", "#ff00d0", "#ff8000", "#80ff00"),
)

PALETTES = {p.name: p for p in (MIDNIGHT, GRAPHITE, HIGHVIS)}

#: Per-role colours, shared with the reports so the two look like one product.
ROLE_COLOURS = {
    "kick": "#e0503a", "snare": "#e08a5a", "clap": "#e0a05a",
    "closed_hat": "#d8c05a", "open_hat": "#c8d05a", "ride": "#a8d06a",
    "crash": "#88d07a", "perc": "#b0c060", "shaker": "#c0d080",
    "drums": "#e06c5a", "bass": "#5a9de0", "sub": "#4a7fd0",
    "other": "#9d7ae0", "chords": "#8a6ad8", "lead": "#e05aa8",
    "pad": "#6ad0c0", "arpeggio": "#c05ad0", "stab": "#b06ad0",
    "vocals": "#f0d05a", "piano": "#7ac0e0", "guitar": "#d08a5a",
    "bassline": "#5a9de0", "melody": "#e05aa8",
}

SEGMENT_COLOURS = {
    "intro": "#4a6fa0", "buildup": "#c8a45a", "drop": "#e05a4a",
    "breakdown": "#6ad0c0", "break": "#5a8ad0", "outro": "#7a7f88",
    "verse": "#7aa0d0", "chorus": "#e08a5a", "bridge": "#9d7ae0",
    "inst": "#6a8fa0", "solo": "#d05a9d", "fill": "#a0a5ae", "transition": "#8a8f98",
}

DECK_COLOURS = ("#5a9de0", "#e06c5a", "#6ad0c0", "#c8a45a")


def stylesheet(palette: Palette = MIDNIGHT, *, stage_mode: bool = False, scale: float = 1.0) -> str:
    """Build the Qt stylesheet for a palette."""
    base = int(round(13 * scale * (1.25 if stage_mode else 1.0)))
    small = max(9, base - 2)
    radius = 7
    pad = round(6 * (1.4 if stage_mode else 1.0))
    control_height = round(26 * (1.5 if stage_mode else 1.0))

    return f"""
* {{
    font-family: "Segoe UI", "SF Pro Text", "Inter", "Ubuntu", sans-serif;
    font-size: {base}px;
    color: {palette.fg};
}}
QWidget {{ background: {palette.bg}; }}
QMainWindow, QDialog {{ background: {palette.bg}; }}

QFrame#Panel, QGroupBox {{
    background: {palette.panel};
    border: 1px solid {palette.line};
    border-radius: {radius}px;
}}
QGroupBox {{
    margin-top: {base + 6}px;
    padding: {pad + 4}px {pad}px {pad}px {pad}px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: {pad + 2}px;
    top: 2px;
    padding: 0 4px;
    color: {palette.muted};
    font-size: {small}px;
    text-transform: uppercase;
    letter-spacing: 1px;
}}

QLabel#Heading {{ font-size: {base + 7}px; font-weight: 700; }}
QLabel#SubHeading {{ font-size: {base + 2}px; font-weight: 600; color: {palette.muted}; }}
QLabel#Muted {{ color: {palette.muted}; font-size: {small}px; }}
QLabel#Value {{ font-size: {base + 9}px; font-weight: 700; }}
QLabel#Mono {{ font-family: "Cascadia Mono", "SF Mono", Consolas, monospace; }}

QPushButton {{
    background: {palette.panel_alt};
    border: 1px solid {palette.line};
    border-radius: {radius - 2}px;
    padding: {pad}px {pad + 6}px;
    min-height: {control_height}px;
}}
QPushButton:hover {{ border-color: {palette.accent}; }}
QPushButton:pressed {{ background: {palette.accent}; color: {palette.bg}; }}
QPushButton:checked {{
    background: {palette.accent}; color: {palette.bg}; border-color: {palette.accent};
    font-weight: 700;
}}
QPushButton:disabled {{ color: {palette.muted}; border-color: {palette.line}; }}
QPushButton#Primary {{
    background: {palette.accent}; color: {palette.bg};
    border: none; font-weight: 700;
}}
QPushButton#Danger {{ background: {palette.bad}; color: {palette.bg}; border: none; }}
QPushButton#Transport {{ min-width: {int(52 * scale)}px; font-weight: 700; }}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    background: {palette.panel_alt};
    border: 1px solid {palette.line};
    border-radius: {radius - 2}px;
    padding: {pad - 1}px {pad}px;
    selection-background-color: {palette.accent};
    selection-color: {palette.bg};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{ border-color: {palette.accent}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{
    background: {palette.panel_alt};
    border: 1px solid {palette.line};
    selection-background-color: {palette.accent};
    selection-color: {palette.bg};
}}

QTabWidget::pane {{
    border: 1px solid {palette.line};
    border-radius: {radius}px;
    top: -1px;
    background: {palette.panel};
}}
QTabBar::tab {{
    background: transparent;
    color: {palette.muted};
    padding: {pad + 2}px {pad + 12}px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 600;
}}
QTabBar::tab:selected {{ color: {palette.fg}; border-bottom-color: {palette.accent}; }}
QTabBar::tab:hover {{ color: {palette.fg}; }}

QSlider::groove:horizontal {{
    height: 4px; background: {palette.line}; border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {palette.fg};
    width: {int(13 * scale)}px; height: {int(13 * scale)}px;
    margin: -{int(5 * scale)}px 0; border-radius: {int(6.5 * scale)}px;
}}
QSlider::sub-page:horizontal {{ background: {palette.accent}; border-radius: 2px; }}
QSlider::groove:vertical {{
    width: 5px; background: {palette.line}; border-radius: 2px;
}}
QSlider::handle:vertical {{
    background: {palette.fg};
    height: {int(20 * scale)}px; width: {int(24 * scale)}px;
    margin: 0 -{int(10 * scale)}px; border-radius: 3px;
}}

QProgressBar {{
    background: {palette.panel_alt};
    border: 1px solid {palette.line};
    border-radius: {radius - 3}px;
    text-align: center;
    height: {int(16 * scale)}px;
}}
QProgressBar::chunk {{ background: {palette.accent}; border-radius: {radius - 4}px; }}

QTableWidget, QTableView, QTreeWidget, QTreeView, QListWidget {{
    background: {palette.panel};
    alternate-background-color: {palette.panel_alt};
    border: 1px solid {palette.line};
    border-radius: {radius}px;
    gridline-color: {palette.line};
    selection-background-color: {palette.accent};
    selection-color: {palette.bg};
}}
QHeaderView::section {{
    background: {palette.panel_alt};
    color: {palette.muted};
    border: none;
    border-bottom: 1px solid {palette.line};
    padding: {pad}px;
    font-size: {small}px;
    font-weight: 600;
    text-transform: uppercase;
}}

QScrollBar:vertical {{ background: transparent; width: 11px; margin: 0; }}
QScrollBar::handle:vertical {{
    background: {palette.line}; border-radius: 5px; min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{ background: {palette.muted}; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; }}
QScrollBar::handle:horizontal {{
    background: {palette.line}; border-radius: 5px; min-width: 28px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QToolTip {{
    background: {palette.panel_alt};
    color: {palette.fg};
    border: 1px solid {palette.accent};
    border-radius: {radius - 3}px;
    padding: 5px 8px;
}}
QStatusBar {{ background: {palette.panel}; border-top: 1px solid {palette.line}; }}
QStatusBar::item {{ border: none; }}
QMenuBar {{ background: {palette.panel}; border-bottom: 1px solid {palette.line}; }}
QMenuBar::item:selected {{ background: {palette.accent}; color: {palette.bg}; }}
QMenu {{ background: {palette.panel_alt}; border: 1px solid {palette.line}; }}
QMenu::item:selected {{ background: {palette.accent}; color: {palette.bg}; }}
QSplitter::handle {{ background: {palette.line}; }}
QCheckBox::indicator, QRadioButton::indicator {{
    width: {int(15 * scale)}px; height: {int(15 * scale)}px;
    border: 1px solid {palette.line}; border-radius: 3px;
    background: {palette.panel_alt};
}}
QCheckBox::indicator:checked {{ background: {palette.accent}; border-color: {palette.accent}; }}
"""


def role_colour(name: str) -> str:
    """Colour for a stem, drum class or part role."""
    return ROLE_COLOURS.get((name or "").lower().replace(" ", "_"), "#7a8090")


def segment_colour(label: str) -> str:
    return SEGMENT_COLOURS.get((label or "").lower(), "#6a7080")
