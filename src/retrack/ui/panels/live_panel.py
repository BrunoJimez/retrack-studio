"""Perform tab: the DJ console.

Two or four decks with waveforms, jog wheels, transport, loops and hot cues,
plus a mixer with per-channel EQ, filter and faders, a crossfader, master
metering and recording.

This is the part that goes to a gig, so the layout prioritises the controls
you reach for under pressure and keeps the panic button always visible.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from retrack.logging_setup import get_logger
from retrack.ui.theme import DECK_COLOURS, MIDNIGHT, Palette
from retrack.ui.widgets import JogWheel, LevelMeter, WaveformView

log = get_logger(__name__)


class DeckWidget(QFrame):
    """One deck: waveform, jog, transport, loops, cues."""

    load_requested = Signal(int)

    def __init__(self, deck, palette: Palette, parent=None) -> None:
        super().__init__(parent)
        self.deck = deck
        self.palette_ = palette
        self.colour = DECK_COLOURS[deck.id % len(DECK_COLOURS)]
        self.setObjectName("Panel")
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(9, 9, 9, 9)
        root.setSpacing(6)

        # ---- header --------------------------------------------------------
        header = QHBoxLayout()
        badge = QLabel(f"DECK {chr(ord('A') + self.deck.id)}")
        badge.setStyleSheet(f"color:{self.colour};font-weight:700;font-size:14px")
        self.title = QLabel("— empty —")
        self.title.setObjectName("SubHeading")

        load_button = QPushButton("Load")
        load_button.setMaximumWidth(58)
        load_button.clicked.connect(lambda: self.load_requested.emit(self.deck.id))

        header.addWidget(badge)
        header.addWidget(self.title, 1)
        header.addWidget(load_button)
        root.addLayout(header)

        # ---- readout -------------------------------------------------------
        readout = QHBoxLayout()
        self.bpm_label = QLabel("—")
        self.bpm_label.setObjectName("Value")
        self.key_label = QLabel("—")
        self.time_label = QLabel("0:00")
        self.time_label.setObjectName("Mono")
        self.remaining_label = QLabel("-0:00")
        self.remaining_label.setObjectName("Mono")
        self.bar_label = QLabel("1.1")
        self.bar_label.setObjectName("Mono")

        for widget, caption in (
            (self.bpm_label, "BPM"), (self.key_label, "KEY"),
            (self.time_label, "TIME"), (self.remaining_label, "LEFT"),
            (self.bar_label, "BAR"),
        ):
            box = QVBoxLayout()
            box.setSpacing(0)
            label = QLabel(caption)
            label.setObjectName("Muted")
            box.addWidget(label)
            box.addWidget(widget)
            readout.addLayout(box)
        readout.addStretch(1)
        root.addLayout(readout)

        # ---- waveforms -----------------------------------------------------
        self.overview = WaveformView(palette=self.palette_)
        self.overview.colour = self.colour
        self.overview.setFixedHeight(58)
        self.overview.seeked.connect(self._seek)
        root.addWidget(self.overview)

        self.detail = WaveformView(palette=self.palette_)
        self.detail.colour = self.colour
        self.detail.window = 8.0  # 8-second scrolling view, as on a CDJ
        self.detail.setFixedHeight(74)
        root.addWidget(self.detail)

        # ---- transport and jog ---------------------------------------------
        controls = QHBoxLayout()
        self.jog = JogWheel(palette=self.palette_, colour=self.colour)
        self.jog.setFixedSize(96, 96)
        self.jog.scratched.connect(lambda delta: self.deck.nudge(delta))
        controls.addWidget(self.jog)

        buttons = QGridLayout()
        buttons.setSpacing(4)

        self.play_button = QPushButton("PLAY")
        self.play_button.setObjectName("Transport")
        self.play_button.setCheckable(True)
        self.play_button.clicked.connect(self._toggle_play)

        cue_button = QPushButton("CUE")
        cue_button.setObjectName("Transport")
        cue_button.clicked.connect(self.deck.cue)

        self.sync_button = QPushButton("SYNC")
        self.sync_button.setCheckable(True)

        keylock_button = QPushButton("KEY")
        keylock_button.setCheckable(True)
        keylock_button.setChecked(self.deck.keylock)
        keylock_button.toggled.connect(lambda v: setattr(self.deck, "keylock", v))

        buttons.addWidget(self.play_button, 0, 0)
        buttons.addWidget(cue_button, 0, 1)
        buttons.addWidget(self.sync_button, 0, 2)
        buttons.addWidget(keylock_button, 0, 3)

        # Loop controls are labelled with their function, not just a number.
        # A bare "4" sitting directly under "SYNC" reads as a second label for
        # SYNC rather than as a four-beat loop.
        for column, beats in enumerate((1, 2, 4, 8)):
            loop_button = QPushButton(f"◍ {beats}")
            loop_button.setToolTip(f"Loop {beats} beats from the playhead")
            loop_button.clicked.connect(
                lambda _=False, b=beats: self.deck.set_loop(b)
            )
            buttons.addWidget(loop_button, 1, column)

        for column, (label, tooltip, slot) in enumerate((
            ("EXIT", "Leave the loop", self.deck.exit_loop),
            ("÷2", "Halve the loop length", self.deck.halve_loop),
            ("×2", "Double the loop length", self.deck.double_loop),
        )):
            button = QPushButton(label)
            button.setToolTip(tooltip)
            button.clicked.connect(slot)
            buttons.addWidget(button, 2, column)

        loop_caption = QLabel("LOOP")
        loop_caption.setObjectName("Muted")
        loop_caption.setAlignment(Qt.AlignCenter)
        buttons.addWidget(loop_caption, 2, 3)

        controls.addLayout(buttons, 1)

        pitch_box = QVBoxLayout()
        pitch_caption = QLabel("PITCH")
        pitch_caption.setObjectName("Muted")
        pitch_box.addWidget(pitch_caption, alignment=Qt.AlignHCenter)
        self.pitch_slider = QSlider(Qt.Vertical)
        self.pitch_slider.setRange(-800, 800)  # ±8.00%
        self.pitch_slider.setValue(0)
        self.pitch_slider.valueChanged.connect(
            lambda v: setattr(self.deck, "pitch", v / 10000.0)
        )
        pitch_box.addWidget(self.pitch_slider, 1, alignment=Qt.AlignHCenter)
        self.pitch_label = QLabel("0.0%")
        self.pitch_label.setObjectName("Mono")
        pitch_box.addWidget(self.pitch_label, alignment=Qt.AlignHCenter)
        controls.addLayout(pitch_box)

        root.addLayout(controls)

        # ---- hot cues ------------------------------------------------------
        cues = QHBoxLayout()
        cues.setSpacing(3)
        self.cue_buttons = []
        for index in range(8):
            button = QPushButton(str(index + 1))
            button.setMaximumWidth(34)
            button.clicked.connect(lambda _=False, i=index: self.deck.jump_to_cue(i))
            cues.addWidget(button)
            self.cue_buttons.append(button)
        root.addLayout(cues)

    def _toggle_play(self) -> None:
        self.deck.toggle()
        self.play_button.setChecked(self.deck.playing)

    def _seek(self, seconds: float) -> None:
        self.deck.seek(seconds)

    def refresh(self) -> None:
        deck = self.deck
        if not deck.loaded:
            return
        self.title.setText(deck.path.name if deck.path else "—")
        self.bpm_label.setText(f"{deck.current_bpm:.2f}")
        self.key_label.setText(deck.camelot or deck.key_name or "—")

        position = deck.position_seconds
        self.time_label.setText(f"{int(position // 60)}:{position % 60:04.1f}")
        remaining = deck.remaining
        self.remaining_label.setText(f"-{int(remaining // 60)}:{remaining % 60:04.1f}")
        if remaining < 30:
            self.remaining_label.setStyleSheet(f"color:{self.palette_.bad};font-weight:700")
        else:
            self.remaining_label.setStyleSheet("")

        bar, beat = deck.bar_beat
        self.bar_label.setText(f"{bar}.{beat}")
        self.pitch_label.setText(f"{deck.pitch_percent():+.1f}%")

        self.overview.set_position(position)
        self.detail.set_position(position)

        phase = 0.0
        if deck.beat_grid.size >= 2:
            phase = deck.beat_position % 1.0
        self.jog.set_state(position, phase, deck.playing)
        self.play_button.setChecked(deck.playing)

        for index, button in enumerate(self.cue_buttons):
            cue = next((c for c in deck.hot_cues if c.index == index), None)
            if cue is not None:
                button.setToolTip(f"{cue.name} @ {cue.position:.1f}s")
                button.setStyleSheet(f"border-color:{cue.colour};color:{cue.colour}")
            else:
                button.setToolTip("empty")

    def on_loaded(self) -> None:
        deck = self.deck
        if deck.buffer is None:
            return
        mono = deck.buffer.mono()
        self.overview.set_audio(mono, deck.sr)
        self.detail.set_audio(mono, deck.sr)
        if deck.analysis is not None:
            self.overview.set_analysis(deck.analysis)
            self.detail.set_analysis(deck.analysis)
        self.overview.cues = deck.hot_cues
        self.detail.cues = deck.hot_cues
        self.refresh()


class ChannelStripWidget(QFrame):
    """One mixer channel."""

    def __init__(self, strip, deck_id: int, palette: Palette, parent=None) -> None:
        super().__init__(parent)
        self.strip = strip
        self.palette_ = palette
        self.setObjectName("Panel")
        self.setMaximumWidth(92)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        label = QLabel(chr(ord("A") + deck_id))
        label.setStyleSheet(
            f"color:{DECK_COLOURS[deck_id % len(DECK_COLOURS)]};"
            "font-weight:700;font-size:15px"
        )
        label.setAlignment(Qt.AlignCenter)
        root.addWidget(label)

        for name, attribute in (("HIGH", "high_gain"), ("MID", "mid_gain"), ("LOW", "low_gain")):
            caption = QLabel(name)
            caption.setObjectName("Muted")
            caption.setAlignment(Qt.AlignCenter)
            root.addWidget(caption)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 200)
            slider.setValue(100)
            slider.valueChanged.connect(
                lambda v, a=attribute: setattr(self.strip, a, v / 100.0)
            )
            root.addWidget(slider)

        filter_caption = QLabel("FILTER")
        filter_caption.setObjectName("Muted")
        filter_caption.setAlignment(Qt.AlignCenter)
        root.addWidget(filter_caption)
        filter_slider = QSlider(Qt.Horizontal)
        filter_slider.setRange(-100, 100)
        filter_slider.setValue(0)
        filter_slider.valueChanged.connect(
            lambda v: setattr(self.strip, "filter_position", v / 100.0)
        )
        root.addWidget(filter_slider)

        fader_row = QHBoxLayout()
        self.meter = LevelMeter(palette=palette)
        self.meter.setFixedWidth(11)
        fader_row.addWidget(self.meter)

        self.fader = QSlider(Qt.Vertical)
        self.fader.setRange(0, 100)
        self.fader.setValue(100)
        self.fader.valueChanged.connect(lambda v: setattr(self.strip, "fader", v / 100.0))
        fader_row.addWidget(self.fader, 1)
        root.addLayout(fader_row, 1)

        self.cue_button = QPushButton("CUE")
        self.cue_button.setCheckable(True)
        self.cue_button.toggled.connect(lambda v: setattr(self.strip, "cue", v))
        root.addWidget(self.cue_button)

        self.assign = QComboBox()
        self.assign.addItems(["A", "thru", "B"])
        self.assign.setCurrentText(self.strip.assign)
        self.assign.currentTextChanged.connect(lambda v: setattr(self.strip, "assign", v))
        root.addWidget(self.assign)

    def refresh(self) -> None:
        self.meter.set_level(self.strip.peak_db)


class LivePanel(QWidget):
    """The performance console."""

    def __init__(self, parent=None, palette: Palette = MIDNIGHT, deck_count: int = 2) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.engine = None
        self.deck_widgets: list[DeckWidget] = []
        self.strip_widgets: list[ChannelStripWidget] = []
        self.deck_count = deck_count
        self._analyses: dict[str, object] = {}

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._build()

    def _build(self) -> None:
        from retrack.live import LiveEngine

        self.engine = LiveEngine(deck_count=self.deck_count)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # ---- top bar -------------------------------------------------------
        top = QHBoxLayout()
        self.device_box = QComboBox()
        self.device_box.setMinimumWidth(230)
        self._populate_devices()

        self.engine_button = QPushButton("Start audio")
        self.engine_button.setObjectName("Primary")
        self.engine_button.clicked.connect(self._toggle_engine)

        self.record_button = QPushButton("● REC")
        self.record_button.setCheckable(True)
        self.record_button.toggled.connect(self._toggle_record)

        panic_button = QPushButton("PANIC")
        panic_button.setObjectName("Danger")
        panic_button.clicked.connect(self._panic)

        self.status_label = QLabel("audio stopped")
        self.status_label.setObjectName("Muted")

        top.addWidget(QLabel("Output:"))
        top.addWidget(self.device_box)
        top.addWidget(self.engine_button)
        top.addWidget(self.record_button)
        top.addWidget(self.status_label, 1)
        top.addWidget(panic_button)
        root.addLayout(top)

        # ---- decks + mixer -------------------------------------------------
        body = QHBoxLayout()
        body.setSpacing(8)

        left_decks = QVBoxLayout()
        right_decks = QVBoxLayout()
        for index, deck in enumerate(self.engine.decks):
            widget = DeckWidget(deck, self.palette_)
            widget.load_requested.connect(self._load_deck)
            self.deck_widgets.append(widget)
            (left_decks if index % 2 == 0 else right_decks).addWidget(widget)

        body.addLayout(left_decks, 1)

        mixer_frame = QFrame()
        mixer_frame.setObjectName("Panel")
        mixer_layout = QVBoxLayout(mixer_frame)
        mixer_layout.setContentsMargins(8, 8, 8, 8)

        strips = QHBoxLayout()
        strips.setSpacing(5)
        for index in range(self.deck_count):
            strip_widget = ChannelStripWidget(
                self.engine.mixer.strips[index], index, self.palette_
            )
            self.strip_widgets.append(strip_widget)
            strips.addWidget(strip_widget)
        mixer_layout.addLayout(strips, 1)

        crossfader_caption = QLabel("CROSSFADER")
        crossfader_caption.setObjectName("Muted")
        crossfader_caption.setAlignment(Qt.AlignCenter)
        mixer_layout.addWidget(crossfader_caption)

        self.crossfader = QSlider(Qt.Horizontal)
        self.crossfader.setRange(-100, 100)
        self.crossfader.setValue(0)
        self.crossfader.valueChanged.connect(
            lambda v: setattr(self.engine.mixer, "crossfader", v / 100.0)
        )
        mixer_layout.addWidget(self.crossfader)

        master_row = QHBoxLayout()
        master_caption = QLabel("MASTER")
        master_caption.setObjectName("Muted")
        master_row.addWidget(master_caption)
        self.master_meter = LevelMeter(palette=self.palette_, horizontal=True)
        master_row.addWidget(self.master_meter, 1)
        self.master_label = QLabel("-inf dB")
        self.master_label.setObjectName("Mono")
        master_row.addWidget(self.master_label)
        mixer_layout.addLayout(master_row)

        sync_button = QPushButton("SYNC ALL")
        sync_button.clicked.connect(lambda: self.engine.sync_all())
        mixer_layout.addWidget(sync_button)

        body.addWidget(mixer_frame)
        body.addLayout(right_decks, 1)
        root.addLayout(body, 1)

    def _populate_devices(self) -> None:
        self.device_box.clear()
        self.device_box.addItem("System default", None)
        try:
            for device in self.engine.available_devices():
                self.device_box.addItem(
                    f"{device['name'][:38]} [{device['api']}] "
                    f"{device['latency_ms']:.0f} ms",
                    device["index"],
                )
        except Exception as exc:
            log.debug("device enumeration failed: %s", exc)

    # -- engine -------------------------------------------------------------
    def _toggle_engine(self) -> None:
        if self.engine.stats.running:
            self.engine.stop()
            self._timer.stop()
            self.engine_button.setText("Start audio")
            self.status_label.setText("audio stopped")
        else:
            device = self.device_box.currentData()
            if self.engine.start(device):
                self._timer.start(33)  # 30 fps is plenty for meters
                self.engine_button.setText("Stop audio")
            else:
                self.status_label.setText(
                    "could not open the audio device — install the [live] extra "
                    "or pick another output"
                )

    def _toggle_record(self, on: bool) -> None:
        if on:
            path = self.engine.start_recording()
            self.status_label.setText(f"recording to {path.name}")
        else:
            path = self.engine.stop_recording()
            self.status_label.setText(f"saved {path.name}" if path else "recording stopped")

    def _panic(self) -> None:
        self.engine.panic()
        for widget in self.deck_widgets:
            widget.play_button.setChecked(False)
        self.status_label.setText("PANIC — all decks stopped")

    # -- loading ------------------------------------------------------------
    def _load_deck(self, deck_id: int) -> None:
        from retrack.audio.io import SUPPORTED_EXTENSIONS

        patterns = " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self, f"Load into deck {chr(ord('A') + deck_id)}", "",
            f"Audio ({patterns});;All files (*)",
        )
        if path:
            self.load_into_deck(deck_id, Path(path))

    def load_into_deck(self, deck_id: int, path: Path, analysis=None) -> None:
        """Load a track, analysing it first when we do not already have it."""
        if analysis is None:
            try:
                from retrack.analysis import analyze_file

                self.status_label.setText(f"analysing {path.name}…")
                analysis = analyze_file(path)
            except Exception as exc:
                log.warning("could not analyse %s: %s", path, exc)

        try:
            self.engine.decks[deck_id].load(path, analysis)
            self.deck_widgets[deck_id].on_loaded()
            self.status_label.setText(f"deck {chr(ord('A') + deck_id)}: {path.name}")
        except Exception as exc:
            self.status_label.setText(f"load failed: {exc}")

    # -- refresh ------------------------------------------------------------
    def _refresh(self) -> None:
        for widget in self.deck_widgets:
            widget.refresh()
            if widget.sync_button.isChecked() and not widget.deck.sync_enabled:
                self.engine.sync_deck(widget.deck.id)
        for widget in self.strip_widgets:
            widget.refresh()

        self.master_meter.set_level(self.engine.mixer.master_peak_db)
        peak = self.engine.mixer.master_peak_db
        self.master_label.setText(f"{peak:.1f} dB" if peak > -90 else "-inf dB")

        stats = self.engine.stats
        if stats.running:
            recording = (
                f" · REC {self.engine.recorded_seconds:.0f}s" if self.engine.recording else ""
            )
            self.status_label.setText(
                f"{stats.latency_ms:.1f} ms · load {stats.load * 100:.0f}% · "
                f"{stats.underruns} underruns{recording}"
            )

    def closeEvent(self, event) -> None:
        self._timer.stop()
        if self.engine is not None:
            self.engine.close()
        super().closeEvent(event)
