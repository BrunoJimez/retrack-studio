"""The main window: tabs, menus, status bar and cross-panel wiring."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QTabWidget,
)

from retrack.config import get_settings
from retrack.logging_setup import get_logger
from retrack.ui.panels import (
    AIPanel,
    AnalysisPanel,
    ArrangePanel,
    AuthorshipPanel,
    HardwarePanel,
    LearnPanel,
    LivePanel,
    PluginsPanel,
    ReportsPanel,
    SystemPanel,
)
from retrack.ui.theme import PALETTES, stylesheet
from retrack.version import APP_NAME, APP_TAGLINE, __version__

log = get_logger(__name__)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.settings = get_settings()
        self.palette_ = PALETTES.get(self.settings.ui.theme, PALETTES["midnight"])

        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1500, 940)
        self.setMinimumSize(1080, 700)

        self._build_tabs()
        self._build_menu()
        self._build_status()
        self._wire()
        self.apply_theme()

    # -- construction -------------------------------------------------------
    def _build_tabs(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        self.analysis_panel = AnalysisPanel(palette=self.palette_)
        self.arrange_panel = ArrangePanel(palette=self.palette_)
        self.learn_panel = LearnPanel(palette=self.palette_)
        self.live_panel = LivePanel(palette=self.palette_,
                                    deck_count=min(self.settings.live.deck_count, 4))
        self.reports_panel = ReportsPanel(palette=self.palette_)
        self.authorship_panel = AuthorshipPanel(palette=self.palette_)
        self.ai_panel = AIPanel(palette=self.palette_)
        self.plugins_panel = PluginsPanel(palette=self.palette_)
        self.hardware_panel = HardwarePanel(palette=self.palette_)
        self.system_panel = SystemPanel(palette=self.palette_)

        for widget, title in (
            (self.analysis_panel, "Analyse"),
            (self.arrange_panel, "Arrange"),
            (self.learn_panel, "Learn"),
            (self.live_panel, "Perform"),
            (self.reports_panel, "Reports"),
            (self.authorship_panel, "Authorship"),
            (self.ai_panel, "AI advisor"),
            (self.plugins_panel, "Plugins"),
            (self.hardware_panel, "DJ hardware"),
            (self.system_panel, "System"),
        ):
            self.tabs.addTab(widget, title)

        self.setCentralWidget(self.tabs)

    def _build_menu(self) -> None:
        menu = self.menuBar()

        file_menu = menu.addMenu("&File")
        open_action = QAction("&Open track…", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self.analysis_panel.open_file)
        file_menu.addAction(open_action)

        demo_action = QAction("Generate &demo track", self)
        demo_action.triggered.connect(self.analysis_panel.generate_demo)
        file_menu.addAction(demo_action)

        file_menu.addSeparator()
        export_action = QAction("&Export project…", self)
        export_action.setShortcut("Ctrl+E")
        export_action.triggered.connect(self.arrange_panel.export)
        file_menu.addAction(export_action)

        report_action = QAction("Generate &report…", self)
        report_action.setShortcut("Ctrl+R")
        report_action.triggered.connect(self.reports_panel.generate)
        file_menu.addAction(report_action)

        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view_menu = menu.addMenu("&View")
        for name in PALETTES:
            action = QAction(f"Theme: {name}", self)
            action.triggered.connect(lambda _=False, n=name: self.set_theme(n))
            view_menu.addAction(action)
        view_menu.addSeparator()

        stage_action = QAction("&Stage mode (big, high contrast)", self)
        stage_action.setCheckable(True)
        stage_action.setChecked(self.settings.ui.stage_mode)
        stage_action.setShortcut("F11")
        stage_action.toggled.connect(self.set_stage_mode)
        view_menu.addAction(stage_action)

        for index in range(self.tabs.count()):
            action = QAction(f"Go to {self.tabs.tabText(index)}", self)
            action.setShortcut(f"Ctrl+{index + 1}" if index < 9 else "")
            action.triggered.connect(lambda _=False, i=index: self.tabs.setCurrentIndex(i))
            view_menu.addAction(action)

        help_menu = menu.addMenu("&Help")
        about_action = QAction("&About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

        docs_action = QAction("Open the &docs folder", self)
        docs_action.triggered.connect(self.open_docs)
        help_menu.addAction(docs_action)

    def _build_status(self) -> None:
        bar = QStatusBar()
        self.setStatusBar(bar)

        self.status_track = QLabel("no track")
        self.status_backend = QLabel("")
        self.status_backend.setObjectName("Muted")
        self.status_system = QLabel("")
        self.status_system.setObjectName("Muted")

        bar.addWidget(self.status_track, 1)
        bar.addPermanentWidget(self.status_backend)
        bar.addPermanentWidget(self.status_system)

        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._refresh_status)
        self._status_timer.start(2500)
        self._refresh_status()

    def _wire(self) -> None:
        """Connect the panels so an analysis flows to everything that needs it."""
        self.analysis_panel.analysis_ready.connect(self._on_analysis)
        self.arrange_panel.project_ready.connect(self._on_project)
        self.analysis_panel.waveform.seeked.connect(self.arrange_panel.set_position)

    # -- events -------------------------------------------------------------
    def _on_analysis(self, analysis, buffer) -> None:
        self.arrange_panel.set_analysis(analysis, buffer)
        self.reports_panel.set_context(analysis, buffer)
        self.authorship_panel.set_analysis(analysis, buffer)
        self.ai_panel.set_analysis(analysis, buffer)

        self.status_track.setText(f"{analysis.display_name}  —  {analysis.headline()}")
        self.status_backend.setText(
            " · ".join(f"{k}={v}" for k, v in list(analysis.backends.items())[:3])
        )

        # Put it straight on deck A so Perform is usable without re-loading.
        try:
            self.live_panel.load_into_deck(0, Path(analysis.source_path), analysis)
        except Exception as exc:
            log.debug("could not preload deck A: %s", exc)

    def _on_project(self, project, recipe) -> None:
        self.learn_panel.set_recipe(self.arrange_panel.analysis, recipe)
        self.reports_panel.set_context(
            self.arrange_panel.analysis, self.analysis_panel.buffer, project, recipe
        )

    def _refresh_status(self) -> None:
        try:
            from retrack.system.hardware import probe_hardware

            hardware = probe_hardware()
            gpu = hardware.primary_gpu
            self.status_system.setText(
                f"{hardware.tier} · {hardware.physical_cores}c · "
                f"{hardware.ram_total_gb:.0f} GB"
                + (f" · {gpu.name[:22]}" if gpu else "")
            )
        except Exception:
            pass

    # -- theme --------------------------------------------------------------
    def apply_theme(self) -> None:
        scale = self.settings.ui.ui_scale or 1.0
        QApplication.instance().setStyleSheet(
            stylesheet(self.palette_, stage_mode=self.settings.ui.stage_mode, scale=scale)
        )

    def set_theme(self, name: str) -> None:
        self.palette_ = PALETTES.get(name, PALETTES["midnight"])
        self.settings.ui.theme = name
        self.settings.save()
        self.apply_theme()
        QMessageBox.information(
            self, "Theme changed",
            "The theme is applied. Restart RETRACK for the custom-drawn views "
            "(waveforms, highway, arrangement) to pick up the new palette.",
        )

    def set_stage_mode(self, on: bool) -> None:
        self.settings.ui.stage_mode = on
        self.settings.save()
        self.apply_theme()
        if on:
            self.showFullScreen()
        else:
            self.showNormal()

    # -- misc ---------------------------------------------------------------
    def show_about(self) -> None:
        from retrack.system.deps import probe_capabilities

        report = probe_capabilities()
        available = sorted(report.available_keys)
        QMessageBox.about(
            self,
            f"About {APP_NAME}",
            f"<h2>{APP_NAME} {__version__}</h2>"
            f"<p>{APP_TAGLINE}</p>"
            "<p>Free and open source. No paid APIs, no telemetry, no network at "
            "analysis time. MIT licensed; optional components have their own "
            "licenses — see NOTICE.md.</p>"
            f"<p><b>Active components:</b><br>{', '.join(available)}</p>"
            "<p style='color:#8b9099'>Everything RETRACK reports is inferred from "
            "rendered audio. It reproduces what can be measured — not the original "
            "session.</p>",
        )

    def open_docs(self) -> None:
        import webbrowser

        docs = Path(__file__).resolve().parents[3] / "docs"
        if docs.exists():
            webbrowser.open(docs.as_uri())
        else:
            QMessageBox.warning(self, "Docs", f"Documentation folder not found at {docs}")

    def closeEvent(self, event) -> None:
        engine = getattr(self.live_panel, "engine", None)
        if (
            self.settings.ui.confirm_on_exit_during_set
            and engine is not None
            and engine.stats.running
            and any(d.playing for d in engine.decks)
        ):
            answer = QMessageBox.question(
                self, "Still playing",
                "A deck is still playing. Quit anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
        try:
            self.live_panel.closeEvent(event)
        except Exception:
            pass
        super().closeEvent(event)
