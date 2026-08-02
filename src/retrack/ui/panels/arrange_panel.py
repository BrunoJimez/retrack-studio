"""Arrange tab: the reconstructed project, and exporting it.

This is the "almost-finished session" the user asked for — every track,
clip, device and automation lane the analysis could infer, laid out on a bar
grid, with the confidence of each inference visible.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from retrack.logging_setup import get_logger
from retrack.ui.theme import MIDNIGHT, Palette
from retrack.ui.widgets import ArrangementView

log = get_logger(__name__)


class ArrangePanel(QWidget):
    """The reconstructed project view."""

    project_ready = Signal(object, object)  # project, recipe

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.analysis = None
        self.project = None
        self.recipe = None
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # ---- toolbar -------------------------------------------------------
        toolbar = QHBoxLayout()
        self.summary_label = QLabel("Analyse a track first")
        self.summary_label.setObjectName("SubHeading")

        self.separate_lanes = QCheckBox("One lane per drum")
        self.separate_lanes.setChecked(True)
        self.separate_lanes.toggled.connect(self.rebuild)

        self.detect_loops = QCheckBox("Detect loops")
        self.detect_loops.setChecked(True)
        self.detect_loops.toggled.connect(self.rebuild)

        self.format_box = QComboBox()
        self.export_button = QPushButton("Export…")
        self.export_button.setObjectName("Primary")
        self.export_button.clicked.connect(self.export)
        self.export_button.setEnabled(False)

        toolbar.addWidget(self.summary_label, 1)
        toolbar.addWidget(self.separate_lanes)
        toolbar.addWidget(self.detect_loops)
        toolbar.addWidget(QLabel("Format:"))
        toolbar.addWidget(self.format_box)
        toolbar.addWidget(self.export_button)
        root.addLayout(toolbar)

        from retrack.reverse.exporters import EXPORTERS

        for key, (label, _extension, _function) in EXPORTERS.items():
            self.format_box.addItem(f"{label}", key)
        self.format_box.setCurrentIndex(list(EXPORTERS).index("dawproject"))

        # ---- arrangement ---------------------------------------------------
        self.arrangement = ArrangementView(palette=self.palette_)
        root.addWidget(self.arrangement, 3)

        # ---- inspector -----------------------------------------------------
        splitter = QSplitter(Qt.Horizontal)

        tracks_group = QGroupBox("Tracks, devices and automation")
        tracks_layout = QVBoxLayout(tracks_group)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Element", "Detail", "Confidence"])
        self.tree.setAlternatingRowColors(True)
        tracks_layout.addWidget(self.tree)
        splitter.addWidget(tracks_group)

        notes_group = QGroupBox("What this reconstruction can and cannot tell you")
        notes_layout = QVBoxLayout(notes_group)
        self.notes = QTextEdit()
        self.notes.setReadOnly(True)
        notes_layout.addWidget(self.notes)
        splitter.addWidget(notes_group)

        splitter.setSizes([640, 400])
        root.addWidget(splitter, 2)

    # -- data ---------------------------------------------------------------
    def set_analysis(self, analysis, buffer=None) -> None:
        self.analysis = analysis
        self.rebuild()

    def rebuild(self) -> None:
        if self.analysis is None:
            return
        from retrack.reverse import build_project, build_recipe

        self.project = build_project(
            self.analysis,
            sr=self.analysis.sample_rate,
            separate_drum_lanes=self.separate_lanes.isChecked(),
            detect_loops=self.detect_loops.isChecked(),
        )
        self.recipe = build_recipe(self.analysis, self.project)

        self.arrangement.set_project(self.project)
        self._fill_tree()

        statistics = self.project.statistics()
        self.summary_label.setText(
            f"{self.project.name}  ·  {self.project.bpm:.2f} BPM  ·  "
            f"{statistics['tracks']} tracks  ·  {statistics['notes']} notes  ·  "
            f"{statistics['devices']} devices  ·  "
            f"confidence {self.project.confidence:.0%}"
        )
        self.notes.setPlainText("\n\n".join(f"• {n}" for n in self.project.notes))
        self.export_button.setEnabled(True)
        self.project_ready.emit(self.project, self.recipe)

    def _fill_tree(self) -> None:
        self.tree.clear()
        if self.project is None:
            return

        from PySide6.QtGui import QColor

        for track in self.project.tracks:
            item = QTreeWidgetItem([
                track.name,
                track.annotation or f"{track.kind.value}",
                f"{track.confidence:.0%}",
            ])
            item.setForeground(0, QColor(track.colour))
            self.tree.addTopLevelItem(item)

            for device in track.devices:
                child = QTreeWidgetItem([
                    f"  ⚙ {device.name}",
                    ", ".join(f"{k}={v}" for k, v in list(device.parameters.items())[:4]),
                    f"{device.confidence:.0%}",
                ])
                child.setToolTip(1, device.evidence)
                item.addChild(child)

            for lane in track.automation:
                item.addChild(QTreeWidgetItem([
                    f"  ∿ {lane.target}",
                    f"{len(lane.points)} points ({lane.unit})",
                    f"{lane.confidence:.0%}",
                ]))

            for clip in track.clips[:24]:
                # Round, do not truncate. A clip whose start lands on 31.98
                # beats instead of 32.0 belongs to bar 9, and truncating
                # reports bar 8 — which disagrees with the arrangement view
                # directly above it.
                bar = int(round(clip.start / self.project.beats_per_bar)) + 1
                item.addChild(QTreeWidgetItem([
                    f"  ▭ {clip.name or 'clip'}",
                    f"bar {bar}, {len(clip.notes)} notes"
                    + (" (loop)" if clip.loop else ""),
                    "",
                ]))

        if self.project.returns:
            returns_item = QTreeWidgetItem(["Returns", "", ""])
            for track in self.project.returns:
                child = QTreeWidgetItem([track.name, track.annotation, ""])
                for device in track.devices:
                    child.addChild(QTreeWidgetItem([f"  ⚙ {device.name}", device.evidence, ""]))
                returns_item.addChild(child)
            self.tree.addTopLevelItem(returns_item)

        master_item = QTreeWidgetItem(["Master", "inferred chain", ""])
        for device in self.project.master.devices:
            child = QTreeWidgetItem([
                f"  ⚙ {device.name}",
                device.evidence[:110],
                f"{device.confidence:.0%}",
            ])
            child.setToolTip(1, device.evidence)
            master_item.addChild(child)
        self.tree.addTopLevelItem(master_item)

        self.tree.expandToDepth(0)
        for column in range(3):
            self.tree.resizeColumnToContents(column)

    # -- export -------------------------------------------------------------
    def export(self) -> None:
        if self.project is None:
            return
        from retrack.reverse.exporters import EXPORTERS

        key = self.format_box.currentData()
        label, extension, function = EXPORTERS[key]

        suggested = f"{self.project.name}{extension}"
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export as {label}", suggested, f"{label} (*{extension});;All files (*)"
        )
        if not path:
            return

        try:
            kwargs = {}
            if key == "recipe":
                kwargs["recipe"] = self.recipe
            if key in ("rekordbox", "serato", "mixxx", "json"):
                kwargs["analysis"] = self.analysis
            written = function(self.project, Path(path), **kwargs)
            self.summary_label.setText(f"Exported: {written}")
        except Exception as exc:
            log.exception("export failed")
            self.summary_label.setText(f"Export failed: {exc}")

    def set_position(self, seconds: float) -> None:
        if self.project is not None:
            self.arrangement.set_position(self.project.seconds_to_beats(seconds))
