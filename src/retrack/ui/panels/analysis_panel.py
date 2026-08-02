"""Analyse tab: load a track, run the pipeline, inspect what came out."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from retrack.logging_setup import get_logger
from retrack.ui.theme import MIDNIGHT, Palette, role_colour
from retrack.ui.widgets import PianoRollView, StepGridView, WaveformView

log = get_logger(__name__)


class AnalysisWorker(QThread):
    """Runs the pipeline off the UI thread.

    Analysis takes tens of seconds. Doing it on the GUI thread would freeze
    the window, and on Windows that gets the process marked "not responding".
    """

    progress = Signal(str, float)
    finished_ok = Signal(object, object)  # analysis, audio buffer
    failed = Signal(str)

    def __init__(self, path: Path, use_cache: bool = True) -> None:
        super().__init__()
        self.path = path
        self.use_cache = use_cache

    def run(self) -> None:
        try:
            from retrack.analysis import AnalysisPipeline
            from retrack.audio.io import load_audio

            pipeline = AnalysisPipeline(
                progress=lambda stage, fraction: self.progress.emit(stage, fraction)
            )
            analysis = pipeline.analyze(self.path, use_cache=self.use_cache)
            buffer = pipeline.buffer or load_audio(self.path, sr=44100)
            self.finished_ok.emit(analysis, buffer)
        except Exception as exc:
            log.exception("analysis failed")
            self.failed.emit(str(exc))


def _stat_tile(title: str, value: str, note: str, palette: Palette) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(11, 8, 11, 8)
    layout.setSpacing(1)

    key = QLabel(title.upper())
    key.setObjectName("Muted")
    value_label = QLabel(value)
    value_label.setObjectName("Value")
    value_label.setProperty("role", "value")
    note_label = QLabel(note)
    note_label.setObjectName("Muted")

    layout.addWidget(key)
    layout.addWidget(value_label)
    layout.addWidget(note_label)
    frame.setProperty("value_label", value_label)
    frame.setProperty("note_label", note_label)
    return frame


class AnalysisPanel(QWidget):
    """The landing tab."""

    analysis_ready = Signal(object, object)

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.analysis = None
        self.buffer = None
        self._worker: AnalysisWorker | None = None
        self._tiles: dict[str, QFrame] = {}
        self._build()

    # -- construction -------------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # ---- toolbar -------------------------------------------------------
        toolbar = QHBoxLayout()
        self.open_button = QPushButton("Open track…")
        self.open_button.setObjectName("Primary")
        self.open_button.clicked.connect(self.open_file)

        self.reanalyze_button = QPushButton("Re-analyse")
        self.reanalyze_button.setEnabled(False)
        self.reanalyze_button.clicked.connect(lambda: self.analyze(force=True))

        self.demo_button = QPushButton("Generate demo track")
        self.demo_button.clicked.connect(self.generate_demo)

        self.path_label = QLabel("no track loaded")
        self.path_label.setObjectName("Muted")

        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.reanalyze_button)
        toolbar.addWidget(self.demo_button)
        toolbar.addSpacing(10)
        toolbar.addWidget(self.path_label, 1)
        root.addLayout(toolbar)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        # ---- headline stats ------------------------------------------------
        stats = QHBoxLayout()
        stats.setSpacing(8)
        for key, title in (
            ("bpm", "Tempo"), ("key", "Key"), ("meter", "Meter"),
            ("duration", "Duration"), ("loudness", "Loudness"),
            ("groove", "Groove"), ("genre", "Genre"), ("energy", "Energy"),
        ):
            tile = _stat_tile(title, "—", "", self.palette_)
            self._tiles[key] = tile
            stats.addWidget(tile)
        root.addLayout(stats)

        # ---- waveform ------------------------------------------------------
        self.waveform = WaveformView(palette=self.palette_)
        self.waveform.setMinimumHeight(120)
        root.addWidget(self.waveform)

        # ---- detail split --------------------------------------------------
        splitter = QSplitter(Qt.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)

        sections_group = QGroupBox("Arrangement")
        sections_layout = QVBoxLayout(sections_group)
        self.sections_table = QTableWidget(0, 6)
        self.sections_table.setHorizontalHeaderLabels(
            ["Section", "Bars", "Start", "Length", "Energy", "Layers"]
        )
        self.sections_table.horizontalHeader().setStretchLastSection(True)
        self.sections_table.verticalHeader().setVisible(False)
        self.sections_table.setAlternatingRowColors(True)
        sections_layout.addWidget(self.sections_table)
        left_layout.addWidget(sections_group, 2)

        drums_group = QGroupBox("Drum pattern")
        drums_layout = QVBoxLayout(drums_group)
        self.step_grid = StepGridView(palette=self.palette_)
        drums_layout.addWidget(self.step_grid)
        left_layout.addWidget(drums_group, 1)

        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        stems_group = QGroupBox("Layers")
        stems_layout = QVBoxLayout(stems_group)
        self.stems_table = QTableWidget(0, 5)
        self.stems_table.setHorizontalHeaderLabels(
            ["Stem", "Share", "LUFS", "Range", "Width"]
        )
        self.stems_table.horizontalHeader().setStretchLastSection(True)
        self.stems_table.verticalHeader().setVisible(False)
        self.stems_table.setAlternatingRowColors(True)
        self.stems_table.setMaximumHeight(160)
        stems_layout.addWidget(self.stems_table)
        right_layout.addWidget(stems_group)

        roll_group = QGroupBox("Transcribed parts")
        roll_layout = QVBoxLayout(roll_group)
        self.piano_roll = PianoRollView(palette=self.palette_)
        roll_layout.addWidget(self.piano_roll)
        right_layout.addWidget(roll_group, 1)

        details_group = QGroupBox("Details")
        details_layout = QVBoxLayout(details_group)
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setObjectName("Mono")
        details_layout.addWidget(self.details)
        right_layout.addWidget(details_group, 1)

        splitter.addWidget(right)
        splitter.setSizes([560, 480])
        root.addWidget(splitter, 1)

    # -- actions ------------------------------------------------------------
    def open_file(self) -> None:
        from retrack.audio.io import SUPPORTED_EXTENSIONS

        patterns = " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self, "Open an audio file", "", f"Audio ({patterns});;All files (*)"
        )
        if path:
            self.load(Path(path))

    def generate_demo(self) -> None:
        """Render the built-in demo track so the program is usable immediately."""
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[4]
        script = root / "examples" / "generate_demo_track.py"
        if not script.exists():
            self.path_label.setText(f"demo generator not found at {script}")
            return

        self.path_label.setText("rendering the demo track…")
        self.demo_button.setEnabled(False)
        try:
            subprocess.run(
                [sys.executable, str(script)], check=True, capture_output=True, timeout=600
            )
            demo = root / "examples" / "generated" / "retrack_demo_techhouse.wav"
            if demo.exists():
                self.load(demo)
            else:
                self.path_label.setText("the demo generator did not produce a file")
        except Exception as exc:
            self.path_label.setText(f"demo generation failed: {exc}")
        finally:
            self.demo_button.setEnabled(True)

    def load(self, path: Path) -> None:
        self.path = path
        self.path_label.setText(str(path))
        self.analyze(force=False)

    def analyze(self, *, force: bool = False) -> None:
        if not hasattr(self, "path"):
            return
        if self._worker is not None and self._worker.isRunning():
            return

        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.open_button.setEnabled(False)
        self.reanalyze_button.setEnabled(False)

        self._worker = AnalysisWorker(self.path, use_cache=not force)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, stage: str, fraction: float) -> None:
        self.progress.setValue(int(fraction * 1000))
        self.progress.setFormat(f"{stage}  %p%")

    def _on_failed(self, message: str) -> None:
        self.progress.setVisible(False)
        self.open_button.setEnabled(True)
        self.path_label.setText(f"analysis failed: {message}")

    def _on_finished(self, analysis, buffer) -> None:
        self.progress.setVisible(False)
        self.open_button.setEnabled(True)
        self.reanalyze_button.setEnabled(True)
        self.analysis = analysis
        self.buffer = buffer

        self._update_tiles(analysis)
        self.waveform.set_audio(buffer.mono(), buffer.sr)
        self.waveform.set_analysis(analysis)
        self._fill_sections(analysis)
        self._fill_stems(analysis)
        self.piano_roll.set_parts(analysis.parts, analysis.duration)
        if analysis.drums:
            self.step_grid.set_patterns(analysis.drums.patterns, analysis.drums.steps_per_bar)
        self.details.setPlainText("\n".join(analysis.summary_lines()))

        self.analysis_ready.emit(analysis, buffer)

    # -- rendering ----------------------------------------------------------
    def _set_tile(self, key: str, value: str, note: str = "") -> None:
        tile = self._tiles.get(key)
        if tile is None:
            return
        tile.property("value_label").setText(value)
        tile.property("note_label").setText(note)

    def _update_tiles(self, analysis) -> None:
        self._set_tile(
            "bpm", f"{analysis.bpm:.1f}",
            f"BPM · {analysis.rhythm.bpm.confidence_label}" if analysis.rhythm else "BPM",
        )
        self._set_tile("key", analysis.key_name, f"Camelot {analysis.camelot}")
        if analysis.rhythm:
            self._set_tile(
                "meter", str(analysis.rhythm.time_signature),
                f"{analysis.rhythm.bar_count} bars",
            )
        minutes, seconds = divmod(analysis.duration, 60)
        self._set_tile(
            "duration", f"{int(minutes)}:{int(seconds):02d}",
            f"{analysis.sample_rate} Hz · {analysis.channels}ch",
        )
        if analysis.mix and analysis.mix.loudness:
            loudness = analysis.mix.loudness
            self._set_tile(
                "loudness", f"{loudness.get('integrated_lufs', 0):.1f}",
                f"LUFS · LRA {loudness.get('loudness_range_lu', 0):.1f}",
            )
        if analysis.drums:
            self._set_tile(
                "groove", analysis.drums.groove_name[:16], f"{len(analysis.drums.hits)} hits"
            )
        if analysis.genre:
            self._set_tile(
                "genre", analysis.genre[0][0][:14], f"{analysis.genre[0][1]:.0%} match"
            )
        self._set_tile("energy", f"{analysis.energy_level:.0%}", ", ".join(analysis.mood[:2]))

    def _fill_sections(self, analysis) -> None:
        segments = analysis.structure.segments if analysis.structure else []
        self.sections_table.setRowCount(len(segments))
        for row, segment in enumerate(segments):
            bars = (
                f"{segment.start_bar}–{segment.start_bar + segment.bar_length - 1}"
                if segment.bar_length else str(segment.start_bar)
            )
            from retrack.reports.builder import format_time

            values = [
                segment.label, bars,
                format_time(segment.start),
                f"{segment.bar_length} bars",
                f"{segment.energy:.0%}",
                ", ".join(segment.active_stems) or "—",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    from PySide6.QtGui import QColor

                    from retrack.ui.theme import segment_colour

                    item.setForeground(QColor(segment_colour(segment.label)))
                self.sections_table.setItem(row, column, item)
        self.sections_table.resizeColumnsToContents()

    def _fill_stems(self, analysis) -> None:
        stems = list(analysis.stems.items())
        self.stems_table.setRowCount(len(stems))
        for row, (name, info) in enumerate(stems):
            values = [
                name, f"{info.energy_share:.0%}", f"{info.loudness_lufs:.1f}",
                f"{info.freq_low:.0f}–{info.freq_high:.0f} Hz",
                f"{info.stereo_width:.2f}",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    from PySide6.QtGui import QColor

                    item.setForeground(QColor(role_colour(name)))
                self.stems_table.setItem(row, column, item)
        self.stems_table.resizeColumnsToContents()
