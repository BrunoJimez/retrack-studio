"""Learn tab: the Guitar-Hero-style practice view.

Left, the lesson plan with its gating. Right, the highway. Below, the current
step's instructions â€” because the point is not just to hit the notes but to
understand what they are.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from retrack.logging_setup import get_logger
from retrack.ui.theme import MIDNIGHT, Palette
from retrack.ui.widgets import HighwayView

log = get_logger(__name__)


class LearnPanel(QWidget):
    """Practice mode."""

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.analysis = None
        self.recipe = None
        self.plan = None
        self.highway = None
        self.current_lesson = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # ---- toolbar -------------------------------------------------------
        toolbar = QHBoxLayout()
        self.difficulty = QComboBox()
        self.difficulty.addItems(["beginner", "intermediate", "pro"])
        self.difficulty.currentTextChanged.connect(self._rebuild_plan)

        self.rate_slider = QSlider(Qt.Horizontal)
        self.rate_slider.setRange(40, 120)
        self.rate_slider.setValue(100)
        self.rate_slider.setFixedWidth(150)
        self.rate_label = QLabel("100%")
        self.rate_slider.valueChanged.connect(
            lambda v: self.rate_label.setText(f"{v}%")
        )

        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("Primary")
        self.start_button.clicked.connect(self.toggle)
        self.start_button.setEnabled(False)

        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(self.reset)

        toolbar.addWidget(QLabel("Difficulty:"))
        toolbar.addWidget(self.difficulty)
        toolbar.addSpacing(12)
        toolbar.addWidget(QLabel("Tempo:"))
        toolbar.addWidget(self.rate_slider)
        toolbar.addWidget(self.rate_label)
        toolbar.addStretch(1)
        toolbar.addWidget(self.reset_button)
        toolbar.addWidget(self.start_button)
        root.addLayout(toolbar)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFormat("Course progress: %p%")
        root.addWidget(self.progress_bar)

        # ---- body ----------------------------------------------------------
        splitter = QSplitter(Qt.Horizontal)

        lessons_group = QGroupBox("Lessons")
        lessons_layout = QVBoxLayout(lessons_group)
        self.lesson_list = QListWidget()
        self.lesson_list.currentRowChanged.connect(self._select_lesson)
        lessons_layout.addWidget(self.lesson_list)
        lessons_group.setMaximumWidth(330)
        splitter.addWidget(lessons_group)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.highway_view = HighwayView(palette=self.palette_)
        self.highway_view.lane_hit.connect(self._on_hit)
        right_layout.addWidget(self.highway_view, 3)

        instructions_group = QGroupBox("What to do")
        instructions_layout = QVBoxLayout(instructions_group)
        self.instructions = QTextEdit()
        self.instructions.setReadOnly(True)
        self.instructions.setMaximumHeight(190)
        instructions_layout.addWidget(self.instructions)
        right_layout.addWidget(instructions_group, 1)

        self.feedback = QLabel("")
        self.feedback.setWordWrap(True)
        self.feedback.setObjectName("SubHeading")
        right_layout.addWidget(self.feedback)

        splitter.addWidget(right)
        splitter.setSizes([320, 760])
        root.addWidget(splitter, 1)

        hint = QLabel(
            "Keys A S D F G hit lanes 1-5 â€” or click the lanes. "
            "The highway shows what is coming; the line near the bottom is where you play."
        )
        hint.setObjectName("Muted")
        root.addWidget(hint)

    # -- data ---------------------------------------------------------------
    def set_recipe(self, analysis, recipe) -> None:
        self.analysis = analysis
        self.recipe = recipe
        self._rebuild_plan()

    def _rebuild_plan(self) -> None:
        if self.recipe is None:
            return
        from retrack.learn import build_lesson_plan

        beats_per_bar = (
            self.analysis.rhythm.time_signature.beats_per_bar
            if self.analysis and self.analysis.rhythm else 4
        )
        self.plan = build_lesson_plan(
            self.recipe,
            difficulty=self.difficulty.currentText(),
            beats_per_bar=beats_per_bar,
        )
        self._fill_lessons()
        self.start_button.setEnabled(True)

    def _fill_lessons(self) -> None:
        self.lesson_list.clear()
        if self.plan is None:
            return

        mastered = {lesson.index for lesson in self.plan.lessons if lesson.mastered}
        for lesson in self.plan.lessons:
            locked = lesson.prerequisite is not None and lesson.prerequisite not in mastered
            playable = bool(lesson.step.events)
            marker = "âœ“" if lesson.mastered else ("ðŸ”’" if locked else ("â–¶" if playable else "ðŸ“–"))
            item = QListWidgetItem(f"{marker}  {lesson.index}. {lesson.title}")
            item.setData(Qt.UserRole, lesson.index)
            if locked:
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
            self.lesson_list.addItem(item)

        self.progress_bar.setValue(int(self.plan.progress * 100))
        if self.lesson_list.count():
            self.lesson_list.setCurrentRow(0)

    def _select_lesson(self, row: int) -> None:
        if self.plan is None or row < 0 or row >= len(self.plan.lessons):
            return
        lesson = self.plan.lessons[row]
        self.current_lesson = lesson
        step = lesson.step

        html = [
            f"<h3 style='margin:0'>{step.title}</h3>",
            f"<p style='color:#8b9099;margin:4px 0'>{step.category} Â· {step.difficulty} Â· "
            f"~{step.estimated_minutes} min Â· bars {step.start_bar}â€“{step.end_bar}</p>",
            f"<p>{step.explanation}</p>",
        ]
        if step.instructions:
            html.append("<ul>" + "".join(f"<li>{i}</li>" for i in step.instructions) + "</ul>")
        if step.concepts:
            html.append(
                f"<p style='color:#8b9099'>Concepts: {' Â· '.join(step.concepts)}</p>"
            )
        self.instructions.setHtml("".join(html))

        self.rate_slider.setValue(int(lesson.next_rate * 100))
        self._prepare_highway(lesson)

    def _prepare_highway(self, lesson) -> None:
        from retrack.config import get_settings
        from retrack.learn import build_highway

        if not lesson.step.events:
            self.highway = None
            self.highway_view.set_highway(None)
            self.start_button.setEnabled(False)
            self.feedback.setText(
                "This step is something to read and apply, not to drill. "
                "Pick the next lesson when you have done it."
            )
            return

        settings = get_settings()
        settings.learn.playback_rate = self.rate_slider.value() / 100.0
        beats_per_bar = (
            self.analysis.rhythm.time_signature.beats_per_bar
            if self.analysis and self.analysis.rhythm else 4
        )
        self.highway = build_highway(
            lesson.step,
            self.analysis.bpm if self.analysis else 120.0,
            settings=settings,
            beats_per_bar=beats_per_bar,
            loop_bars=lesson.loop_bars,
        )
        self.highway_view.set_highway(self.highway)
        self.start_button.setEnabled(True)
        self.feedback.setText("")

    # -- transport ----------------------------------------------------------
    def toggle(self) -> None:
        if self.highway is None:
            return
        if self.highway.running:
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        if self.highway is None or self.current_lesson is None:
            return
        self._prepare_highway(self.current_lesson)
        if self.highway is None:
            return
        self.highway.start(count_in_bars=1)
        self._timer.start(16)  # ~60 fps
        self.start_button.setText("Stop")
        self.highway_view.setFocus()

    def stop(self) -> None:
        self._timer.stop()
        if self.highway is not None:
            self.highway.stop()
            self._show_summary()
        self.start_button.setText("Start")

    def reset(self) -> None:
        self.stop()
        if self.highway is not None:
            self.highway.reset()
            self.highway_view.update()
        self.feedback.setText("")

    def _tick(self) -> None:
        if self.highway is None:
            return
        self.highway.tick()
        self.highway.expire_missed()
        self.highway_view.update()

    def _on_hit(self, lane: int) -> None:
        if self.highway is None or not self.highway.running:
            return
        result = self.highway.hit(lane)
        self.highway_view.flash(lane, result.judgement.value)

    def _show_summary(self) -> None:
        if self.highway is None or self.current_lesson is None:
            return
        summary = self.highway.summary()
        if summary.total_notes == 0:
            return
        message = self.current_lesson.record(
            summary.accuracy, self.rate_slider.value() / 100.0
        )
        lines = [f"<b>{message}</b>", *summary.feedback()]
        self.feedback.setText("<br>".join(lines))

        from retrack.learn.lessons import remediation_drill

        drill = remediation_drill(self.current_lesson, summary)
        if drill is not None:
            self.feedback.setText(
                self.feedback.text()
                + f"<br><span style='color:#c8a45a'>Suggested drill: {drill.title}</span>"
            )
        self._fill_lessons()
