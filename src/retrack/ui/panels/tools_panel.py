"""Reports, authorship, AI, plugins, hardware and settings tabs.

These share a shape â€” run something, show the result â€” so they live together
and share the worker plumbing.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from retrack.logging_setup import get_logger
from retrack.ui.theme import MIDNIGHT, Palette

log = get_logger(__name__)


class _Worker(QThread):
    """Runs any callable off the UI thread."""

    done = Signal(object)
    failed = Signal(str)
    note = Signal(str)

    def __init__(self, function, *args, **kwargs) -> None:
        super().__init__()
        self._function = function
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        try:
            self.done.emit(self._function(*self._args, **self._kwargs))
        except Exception as exc:
            log.exception("background task failed")
            self.failed.emit(str(exc))


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


class ReportsPanel(QWidget):
    """Generate and preview the full report."""

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.analysis = None
        self.buffer = None
        self.project = None
        self.recipe = None
        self.originality = None
        self._worker: _Worker | None = None
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)

        toolbar = QHBoxLayout()
        self.language = QComboBox()
        self.language.addItem("PortuguÃªs (BR)", "pt_BR")
        self.language.addItem("English", "en")

        self.include_authorship = QCheckBox("Include authorship check")
        self.use_llm = QCheckBox("Use the local LLM for prose")

        self.html_check = QCheckBox("HTML")
        self.html_check.setChecked(True)
        self.pdf_check = QCheckBox("PDF")
        self.pdf_check.setChecked(True)
        self.md_check = QCheckBox("Markdown")
        self.json_check = QCheckBox("JSON")
        self.score_check = QCheckBox("MusicXML score")
        self.score_check.setChecked(True)

        self.generate_button = QPushButton("Generate report")
        self.generate_button.setObjectName("Primary")
        self.generate_button.clicked.connect(self.generate)
        self.generate_button.setEnabled(False)

        toolbar.addWidget(QLabel("Language:"))
        toolbar.addWidget(self.language)
        toolbar.addSpacing(10)
        for widget in (self.html_check, self.pdf_check, self.md_check,
                       self.json_check, self.score_check):
            toolbar.addWidget(widget)
        toolbar.addSpacing(10)
        toolbar.addWidget(self.include_authorship)
        toolbar.addWidget(self.use_llm)
        toolbar.addStretch(1)
        toolbar.addWidget(self.generate_button)
        root.addLayout(toolbar)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        self.preview = QTextBrowser()
        self.preview.setOpenExternalLinks(True)
        self.preview.setHtml(
            "<p style='color:#8b9099'>Analyse a track, then generate a report. "
            "The HTML report is a single self-contained file with every chart "
            "embedded â€” you can email it or archive it and it will still render.</p>"
        )
        root.addWidget(self.preview, 1)

        self.status = QLabel("")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

    def set_context(self, analysis, buffer, project=None, recipe=None) -> None:
        self.analysis = analysis
        self.buffer = buffer
        self.project = project
        self.recipe = recipe
        self.generate_button.setEnabled(analysis is not None)

    def generate(self) -> None:
        if self.analysis is None:
            return

        directory = QFileDialog.getExistingDirectory(self, "Where should the report go?")
        if not directory:
            return
        out = Path(directory)

        formats = []
        if self.html_check.isChecked():
            formats.append("html")
        if self.pdf_check.isChecked():
            formats.append("pdf")
        if self.md_check.isChecked():
            formats.append("markdown")
        if self.json_check.isChecked():
            formats.append("json")

        self.progress.setVisible(True)
        self.generate_button.setEnabled(False)
        self.status.setText("generatingâ€¦")

        self._worker = _Worker(self._generate, out, tuple(formats))
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _generate(self, out: Path, formats: tuple[str, ...]) -> dict:
        from retrack.ai import advise
        from retrack.analysis.score import export_musicxml
        from retrack.reports import ReportBundle, export_all
        from retrack.reverse import build_project, build_recipe

        project = self.project or build_project(self.analysis, sr=self.analysis.sample_rate)
        recipe = self.recipe or build_recipe(self.analysis, project)
        language = self.language.currentData()
        advice = advise(self.analysis, use_llm=self.use_llm.isChecked(), language=language)

        originality = None
        if self.include_authorship.isChecked():
            from retrack.authorship import ReferenceDatabase, screen_track
            from retrack.config import get_settings

            with ReferenceDatabase(get_settings().paths.reference_db) as database:
                if database.track_count():
                    originality = screen_track(self.analysis, database)

        score = None
        if self.score_check.isChecked():
            score = export_musicxml(self.analysis, out / f"{Path(self.analysis.source_path).stem}.musicxml")

        bundle = ReportBundle(
            analysis=self.analysis, project=project, recipe=recipe, advice=advice,
            originality=originality,
            audio=self.buffer.mono() if self.buffer is not None else None,
            sr=self.buffer.sr if self.buffer is not None else 44100,
            language=language, score_file=str(score) if score else None,
        )
        written = export_all(
            bundle, out, stem=Path(self.analysis.source_path).stem, formats=formats
        )
        if score:
            written["score"] = score
        return written

    def _on_done(self, written: dict) -> None:
        self.progress.setVisible(False)
        self.generate_button.setEnabled(True)
        self.status.setText(
            "Wrote: " + ", ".join(f"{k} â†’ {v.name}" for k, v in written.items())
        )
        html = written.get("html")
        if html and html.exists():
            try:
                self.preview.setHtml(html.read_text(encoding="utf-8"))
            except Exception as exc:
                self.status.setText(f"{self.status.text()}  (preview failed: {exc})")

    def _on_failed(self, message: str) -> None:
        self.progress.setVisible(False)
        self.generate_button.setEnabled(True)
        self.status.setText(f"failed: {message}")


# ---------------------------------------------------------------------------
# Authorship
# ---------------------------------------------------------------------------


class AuthorshipPanel(QWidget):
    """Reference library management and plagiarism screening."""

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.analysis = None
        self.report = None
        self._worker: _Worker | None = None
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)

        disclaimer = QLabel(
            "RETRACK measures similarity against the reference library you build. "
            "It cannot compare against all recorded music, and similarity is not "
            "infringement. Treat every figure here as evidence to examine, never as "
            "a verdict. See docs/LEGAL.md."
        )
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet(
            f"background:{self.palette_.panel_alt};border:1px solid {self.palette_.warn};"
            "border-radius:7px;padding:10px"
        )
        root.addWidget(disclaimer)

        toolbar = QHBoxLayout()
        add_button = QPushButton("Add folder to libraryâ€¦")
        add_button.clicked.connect(self.add_folder)
        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self.refresh_library)
        self.screen_button = QPushButton("Screen the loaded track")
        self.screen_button.setObjectName("Primary")
        self.screen_button.clicked.connect(self.screen)
        self.screen_button.setEnabled(False)

        self.library_label = QLabel("library: â€”")
        self.library_label.setObjectName("Muted")

        toolbar.addWidget(add_button)
        toolbar.addWidget(refresh_button)
        toolbar.addWidget(self.library_label, 1)
        toolbar.addWidget(self.screen_button)
        root.addLayout(toolbar)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        splitter = QSplitter(Qt.Horizontal)

        library_group = QGroupBox("Reference library")
        library_layout = QVBoxLayout(library_group)
        self.library_table = QTableWidget(0, 4)
        self.library_table.setHorizontalHeaderLabels(["Artist", "Title", "BPM", "Key"])
        self.library_table.horizontalHeader().setStretchLastSection(True)
        self.library_table.verticalHeader().setVisible(False)
        library_layout.addWidget(self.library_table)
        splitter.addWidget(library_group)

        results_group = QGroupBox("Result")
        results_layout = QVBoxLayout(results_group)
        self.results = QTextEdit()
        self.results.setReadOnly(True)
        self.results.setObjectName("Mono")
        results_layout.addWidget(self.results)
        splitter.addWidget(results_group)

        splitter.setSizes([380, 620])
        root.addWidget(splitter, 1)

        self.refresh_library()

    def set_analysis(self, analysis, buffer=None) -> None:
        self.analysis = analysis
        self.screen_button.setEnabled(analysis is not None)

    def refresh_library(self) -> None:
        from retrack.authorship import ReferenceDatabase
        from retrack.config import get_settings

        try:
            with ReferenceDatabase(get_settings().paths.reference_db) as database:
                tracks = database.all_tracks()
                statistics = database.stats()
            self.library_label.setText(
                f"library: {statistics['tracks']} tracks, "
                f"{statistics['hashes']:,} fingerprint hashes, {statistics['size_mb']} MB"
            )
            self.library_table.setRowCount(len(tracks))
            for row, track in enumerate(tracks):
                for column, value in enumerate((
                    track.artist or "â€”", track.title or Path(track.path).stem,
                    f"{track.bpm:.1f}" if track.bpm else "â€”", track.key_name or "â€”",
                )):
                    self.library_table.setItem(row, column, QTableWidgetItem(value))
            self.library_table.resizeColumnsToContents()
        except Exception as exc:
            self.library_label.setText(f"library unavailable: {exc}")

    def add_folder(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Folder of reference tracks (material you own or licensed)"
        )
        if not directory:
            return
        self.progress.setVisible(True)
        self._worker = _Worker(self._index, Path(directory))
        self._worker.done.connect(lambda _: (self.progress.setVisible(False),
                                             self.refresh_library()))
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _index(self, folder: Path) -> int:
        from retrack.analysis import analyze_file
        from retrack.audio.io import SUPPORTED_EXTENSIONS
        from retrack.authorship import ReferenceDatabase
        from retrack.config import get_settings

        files = [
            p for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        added = 0
        with ReferenceDatabase(get_settings().paths.reference_db) as database:
            for path in files:
                try:
                    analysis = analyze_file(path)
                    database.add_track(
                        path, title=analysis.title, artist=analysis.artist,
                        bpm=analysis.bpm, key_name=analysis.key_name,
                        embedding=analysis.timbre.embedding if analysis.timbre else None,
                    )
                    added += 1
                except Exception as exc:
                    log.warning("could not index %s: %s", path.name, exc)
        return added

    def screen(self) -> None:
        if self.analysis is None:
            return
        self.progress.setVisible(True)
        self.screen_button.setEnabled(False)
        self._worker = _Worker(self._screen)
        self._worker.done.connect(self._on_screened)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _screen(self):
        from retrack.authorship import ReferenceDatabase, screen_track
        from retrack.config import get_settings

        with ReferenceDatabase(get_settings().paths.reference_db) as database:
            if database.track_count() == 0:
                raise RuntimeError(
                    "The reference library is empty. Add material you own or have "
                    "licensed, and the originality figure will describe this track "
                    "relative to it."
                )
            return screen_track(self.analysis, database)

    def _on_screened(self, report) -> None:
        self.progress.setVisible(False)
        self.screen_button.setEnabled(True)
        self.report = report
        self.results.setPlainText("\n".join(report.summary_lines()))

    def _on_failed(self, message: str) -> None:
        self.progress.setVisible(False)
        self.screen_button.setEnabled(True)
        self.results.setPlainText(f"failed: {message}")


# ---------------------------------------------------------------------------
# AI advisor
# ---------------------------------------------------------------------------


class AIPanel(QWidget):
    """The local AI advisor and its model configuration."""

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.analysis = None
        self._worker: _Worker | None = None
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)

        note = QLabel(
            "Every finding below is computed by a deterministic rule engine â€” no model "
            "invents numbers. A local open-weight LLM, if you have one, only rewrites "
            "those findings as prose. Nothing is sent anywhere."
        )
        note.setWordWrap(True)
        note.setObjectName("Muted")
        root.addWidget(note)

        toolbar = QHBoxLayout()
        self.language = QComboBox()
        self.language.addItem("PortuguÃªs (BR)", "pt_BR")
        self.language.addItem("English", "en")
        self.use_llm = QCheckBox("Use the local LLM")
        self.analyze_button = QPushButton("Analyse")
        self.analyze_button.setObjectName("Primary")
        self.analyze_button.clicked.connect(self.run)
        self.analyze_button.setEnabled(False)

        toolbar.addWidget(QLabel("Language:"))
        toolbar.addWidget(self.language)
        toolbar.addWidget(self.use_llm)
        toolbar.addStretch(1)
        toolbar.addWidget(self.analyze_button)
        root.addLayout(toolbar)

        splitter = QSplitter(Qt.Horizontal)

        runtime_group = QGroupBox("Local model")
        runtime_layout = QVBoxLayout(runtime_group)
        self.runtime_info = QTextEdit()
        self.runtime_info.setReadOnly(True)
        self.runtime_info.setObjectName("Mono")
        runtime_layout.addWidget(self.runtime_info)
        rescan = QPushButton("Rescan for GGUF models")
        rescan.clicked.connect(self.refresh_runtime)
        runtime_layout.addWidget(rescan)
        runtime_group.setMaximumWidth(400)
        splitter.addWidget(runtime_group)

        advice_group = QGroupBox("Findings")
        advice_layout = QVBoxLayout(advice_group)
        self.advice_view = QTextBrowser()
        advice_layout.addWidget(self.advice_view)
        splitter.addWidget(advice_group)

        splitter.setSizes([380, 700])
        root.addWidget(splitter, 1)

        self.refresh_runtime()

    def refresh_runtime(self) -> None:
        from retrack.ai import describe_runtime

        info = describe_runtime()
        lines = [
            f"llama-cpp installed : {info['llama_cpp_installed']}",
            f"usable VRAM         : {info['usable_vram_gb']:.1f} GB",
            f"worker threads      : {info['threads']}",
            "",
            "GGUF models found:",
        ]
        lines.extend(f"  {p}" for p in info["models_found"]) if info["models_found"] else \
            lines.append("  (none)")
        if info["recommended"]:
            recommended = info["recommended"]
            lines += [
                "",
                "Recommended for this machine:",
                f"  {recommended['label']}",
                f"  license : {recommended['license']}",
                f"  size    : {recommended['download_gb']:.1f} GB",
                f"  source  : {recommended['source']}",
                f"  {recommended['notes']}",
            ]
        lines += ["", info["note"]]
        self.runtime_info.setPlainText("\n".join(lines))

    def set_analysis(self, analysis, buffer=None) -> None:
        self.analysis = analysis
        self.analyze_button.setEnabled(analysis is not None)

    def run(self) -> None:
        if self.analysis is None:
            return
        self.analyze_button.setEnabled(False)
        self._worker = _Worker(self._advise)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(
            lambda m: (self.advice_view.setPlainText(f"failed: {m}"),
                       self.analyze_button.setEnabled(True))
        )
        self._worker.start()

    def _advise(self):
        from retrack.ai import advise

        return advise(
            self.analysis,
            use_llm=self.use_llm.isChecked(),
            language=self.language.currentData(),
        )

    def _on_done(self, advice) -> None:
        self.analyze_button.setEnabled(True)
        colours = {
            "problem": self.palette_.bad, "warning": self.palette_.warn,
            "tip": self.palette_.good, "info": self.palette_.accent,
        }
        html = []
        if advice.prose:
            html.append(
                f"<div style='background:{self.palette_.panel_alt};padding:12px;"
                f"border-radius:8px'>{advice.prose.replace(chr(10), '<br>')}"
                f"<p style='color:{self.palette_.muted};font-size:11px'>"
                f"prose by {advice.method}</p></div>"
            )
        for category, items in advice.by_category().items():
            html.append(f"<h3 style='color:{self.palette_.muted}'>{category.upper()}</h3>")
            for insight in items:
                colour = colours.get(insight.severity, self.palette_.accent)
                html.append(
                    f"<div style='border-left:3px solid {colour};padding-left:11px;"
                    f"margin:11px 0'>"
                    f"<b>{insight.title}</b> "
                    f"<span style='color:{self.palette_.muted};font-size:11px'>"
                    f"({insight.confidence:.0%})</span><br>"
                    f"{insight.observation}"
                    + (f"<br><i style='color:{self.palette_.muted}'>{insight.why}</i>"
                       if insight.why else "")
                    + (f"<br>â†’ {insight.action.replace(chr(10), '<br>â†’ ')}"
                       if insight.action else "")
                    + "</div>"
                )
        self.advice_view.setHtml("".join(html))


# ---------------------------------------------------------------------------
# Plugins and hardware
# ---------------------------------------------------------------------------


class PluginsPanel(QWidget):
    """Scan and inspect VST3/CLAP/AU plugins, and native Python extensions."""

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self._worker: _Worker | None = None
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)

        toolbar = QHBoxLayout()
        self.scan_button = QPushButton("Scan for plugins")
        self.scan_button.setObjectName("Primary")
        self.scan_button.clicked.connect(self.scan)
        add_path_button = QPushButton("Add folderâ€¦")
        add_path_button.clicked.connect(self.add_path)
        self.search = QLineEdit()
        self.search.setPlaceholderText("filter by nameâ€¦")
        self.search.textChanged.connect(self.refresh)
        self.status = QLabel("")
        self.status.setObjectName("Muted")

        toolbar.addWidget(self.scan_button)
        toolbar.addWidget(add_path_button)
        toolbar.addWidget(self.search, 1)
        toolbar.addWidget(self.status)
        root.addLayout(toolbar)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Name", "Format", "Type", "Params", "Path"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        root.addWidget(self.table, 2)

        native_group = QGroupBox("Native RETRACK plugins (Python)")
        native_layout = QVBoxLayout(native_group)
        self.native_list = QListWidget()
        native_layout.addWidget(self.native_list)
        hint = QLabel(
            "Drop a .py file implementing RetrackPlugin into the plugins folder to add "
            "an analysis stage, an exporter or a rule to the advisor. "
            "See docs/PLUGINS.md."
        )
        hint.setWordWrap(True)
        hint.setObjectName("Muted")
        native_layout.addWidget(hint)
        root.addWidget(native_group, 1)

        self.refresh()
        self.refresh_native()

    def add_path(self) -> None:
        from retrack.config import get_settings

        directory = QFileDialog.getExistingDirectory(self, "Plugin folder")
        if not directory:
            return
        settings = get_settings()
        if directory not in settings.plugins.scan_paths:
            settings.plugins.scan_paths.append(directory)
            settings.save()
        self.status.setText(f"added {directory}")

    def scan(self) -> None:
        self.progress.setVisible(True)
        self.scan_button.setEnabled(False)
        self._worker = _Worker(self._scan)
        self._worker.done.connect(self._on_scanned)
        self._worker.failed.connect(
            lambda m: (self.status.setText(f"scan failed: {m}"),
                       self.progress.setVisible(False),
                       self.scan_button.setEnabled(True))
        )
        self._worker.start()

    def _scan(self) -> dict:
        from retrack.config import get_settings
        from retrack.plugins import PluginRegistry

        settings = get_settings()
        with PluginRegistry() as registry:
            registry.scan(
                [Path(p) for p in settings.plugins.scan_paths] or None,
                blacklist=settings.plugins.blacklist,
                timeout=settings.plugins.scan_timeout_s,
            )
            return registry.stats()

    def _on_scanned(self, statistics: dict) -> None:
        self.progress.setVisible(False)
        self.scan_button.setEnabled(True)
        self.status.setText(
            f"{statistics['total']} found Â· {statistics['instruments']} instruments Â· "
            f"{statistics['effects']} effects"
        )
        self.refresh()

    def refresh(self) -> None:
        from retrack.plugins import PluginRegistry

        try:
            with PluginRegistry() as registry:
                query = self.search.text().strip()
                plugins = registry.search(query) if query else registry.all_plugins()
        except Exception as exc:
            self.status.setText(f"registry unavailable: {exc}")
            return

        self.table.setRowCount(len(plugins))
        for row, plugin in enumerate(plugins):
            for column, value in enumerate((
                plugin.name, plugin.format,
                "instrument" if plugin.is_instrument else "effect",
                str(plugin.parameters), plugin.path,
            )):
                self.table.setItem(row, column, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()

        if not plugins and not self.status.text():
            from retrack.system import deps

            if not deps.has("pedalboard"):
                self.status.setText(
                    'plugin hosting needs pedalboard â€” pip install -e ".[plugins]" '
                    "(GPL-3.0, see NOTICE.md)"
                )

    def refresh_native(self) -> None:
        from retrack.plugins import NativePluginLoader

        loader = NativePluginLoader()
        loader.load_all()
        self.native_list.clear()
        for plugin in loader.plugins:
            self.native_list.addItem(
                f"{plugin.name} {plugin.version} â€” {plugin.category} â€” {plugin.description}"
            )
        for path, error in loader.errors:
            self.native_list.addItem(f"[failed] {path}: {error}")
        if not loader.plugins and not loader.errors:
            for directory in loader.directories:
                self.native_list.addItem(f"(no plugins in {directory})")


class HardwarePanel(QWidget):
    """DJ controller and audio interface compatibility."""

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)

        toolbar = QHBoxLayout()
        refresh = QPushButton("Rescan hardware")
        refresh.setObjectName("Primary")
        refresh.clicked.connect(self.refresh)
        toolbar.addWidget(refresh)
        toolbar.addStretch(1)
        root.addLayout(toolbar)

        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setObjectName("Mono")
        root.addWidget(self.output, 1)

        self.refresh()

    def refresh(self) -> None:
        from retrack.hardware import check_compatibility

        try:
            report = check_compatibility()
            self.output.setPlainText("\n".join(report.summary_lines()))
        except Exception as exc:
            self.output.setPlainText(f"hardware probe failed: {exc}")


class SystemPanel(QWidget):
    """Hardware profile, capabilities and the model plan."""

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)

        toolbar = QHBoxLayout()
        refresh = QPushButton("Re-probe")
        refresh.setObjectName("Primary")
        refresh.clicked.connect(self.refresh)
        toolbar.addWidget(refresh)
        toolbar.addStretch(1)
        root.addLayout(toolbar)

        splitter = QSplitter(Qt.Horizontal)

        hardware_group = QGroupBox("This machine")
        hardware_layout = QVBoxLayout(hardware_group)
        self.hardware_text = QTextEdit()
        self.hardware_text.setReadOnly(True)
        self.hardware_text.setObjectName("Mono")
        hardware_layout.addWidget(self.hardware_text)
        splitter.addWidget(hardware_group)

        capability_group = QGroupBox("Capabilities and models")
        capability_layout = QVBoxLayout(capability_group)
        self.capability_text = QTextEdit()
        self.capability_text.setReadOnly(True)
        self.capability_text.setObjectName("Mono")
        capability_layout.addWidget(self.capability_text)
        splitter.addWidget(capability_group)

        root.addWidget(splitter, 1)
        self.refresh()

    def refresh(self) -> None:
        from retrack.system.deps import probe_capabilities
        from retrack.system.hardware import probe_hardware
        from retrack.system.model_selector import plan_models

        hardware = probe_hardware(refresh=True)
        lines = list(hardware.summary_lines())
        if hardware.notes:
            lines += ["", "Notes:"]
            lines += [f"  â€¢ {n}" for n in hardware.notes]
        self.hardware_text.setPlainText("\n".join(lines))

        report = probe_capabilities()
        plan = plan_models(hardware)
        text = [*report.summary_lines(), "", "MODEL PLAN", "", *plan.summary_lines()]
        if plan.warnings:
            text += ["", "Warnings:", *(f"  ! {w}" for w in plan.warnings)]
        self.capability_text.setPlainText("\n".join(text))
