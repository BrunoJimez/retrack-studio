"""Custom Qt widgets: waveforms, timelines, piano rolls, meters, the highway.

All drawing is plain ``QPainter``. That is a deliberate choice over pulling in
a charting library: these views need to redraw at 60 fps while audio is
running, and they need pixel control over things no generic chart offers â€” a
beat grid, a playhead, cue flags, note velocities.

The expensive part of a waveform is reducing millions of samples to a few
hundred min/max pairs. That happens once, off the paint path, and is cached.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from retrack.ui.theme import MIDNIGHT, Palette, role_colour, segment_colour


def _c(value: str, alpha: int = 255) -> QColor:
    colour = QColor(value)
    colour.setAlpha(alpha)
    return colour


# ---------------------------------------------------------------------------
# Waveform
# ---------------------------------------------------------------------------


def compute_peaks(samples: np.ndarray, buckets: int) -> tuple[np.ndarray, np.ndarray]:
    """Reduce audio to ``buckets`` min/max pairs.

    Drawing every sample is both impossibly slow and wrong: a 4-minute track
    at 44.1 kHz has ~10 million samples for maybe 1200 pixels. Min/max per
    bucket is what makes a waveform look like a waveform instead of a smear.
    """
    if samples.ndim > 1:
        samples = samples.mean(axis=0)
    if samples.size == 0 or buckets <= 0:
        return np.zeros(max(buckets, 1)), np.zeros(max(buckets, 1))

    size = samples.size // buckets
    if size < 1:
        padded = np.pad(samples, (0, buckets - samples.size % buckets or 0))
        return padded[:buckets], padded[:buckets]

    trimmed = samples[: size * buckets].reshape(buckets, size)
    return trimmed.min(axis=1), trimmed.max(axis=1)


class WaveformView(QWidget):
    """Scrolling or full-track waveform with a beat grid, sections and cues."""

    seeked = Signal(float)  # seconds

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.setMinimumHeight(84)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setMouseTracking(True)

        self.samples: np.ndarray | None = None
        self.sr = 44100
        self.duration = 0.0
        self.position = 0.0
        self.beats: np.ndarray = np.array([])
        self.downbeats: np.ndarray = np.array([])
        self.segments: list = []
        self.cues: list = []
        self.colour = palette.accent
        #: 0 = whole track, >0 = seconds visible around the playhead.
        self.window = 0.0
        self.show_grid = True

        self._peaks: tuple[np.ndarray, np.ndarray] | None = None
        self._peak_width = 0
        self._hover_x = -1.0

    # -- data ---------------------------------------------------------------
    def set_audio(self, samples: np.ndarray, sr: int) -> None:
        self.samples = samples
        self.sr = sr
        self.duration = (samples.shape[-1] / sr) if samples.size else 0.0
        self._peaks = None
        self.update()

    def set_analysis(self, analysis) -> None:
        if analysis is None:
            return
        if analysis.rhythm is not None:
            self.beats = analysis.rhythm.beats
            self.downbeats = analysis.rhythm.downbeats
        if analysis.structure is not None:
            self.segments = analysis.structure.segments
        self.update()

    def set_position(self, seconds: float) -> None:
        self.position = seconds
        self.update()

    # -- geometry -----------------------------------------------------------
    def _visible_range(self) -> tuple[float, float]:
        if self.window <= 0 or self.duration <= 0:
            return 0.0, max(self.duration, 1e-6)
        # Clamp to the track. Without this a scrolling view centred at 0:00
        # shows a ruler running -1:57, -1:58, -1:59, 0:00, which is nonsense
        # and makes the deck look broken the moment a track is loaded.
        half = self.window / 2
        start = self.position - half
        if start < 0.0:
            return 0.0, self.window
        if self.position + half > self.duration:
            return max(0.0, self.duration - self.window), self.duration
        return start, self.position + half

    def _time_to_x(self, time: float, width: int) -> float:
        start, end = self._visible_range()
        span = max(end - start, 1e-6)
        return (time - start) / span * width

    def _x_to_time(self, x: float, width: int) -> float:
        start, end = self._visible_range()
        return start + (x / max(width, 1)) * (end - start)

    # -- painting -----------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        width, height = self.width(), self.height()
        palette = self.palette_

        painter.fillRect(self.rect(), _c(palette.panel))

        if self.samples is None or self.duration <= 0:
            painter.setPen(_c(palette.muted))
            painter.drawText(self.rect(), Qt.AlignCenter, "no track loaded")
            return

        start, end = self._visible_range()

        # -- section bands --------------------------------------------------
        for segment in self.segments:
            x0 = self._time_to_x(segment.start, width)
            x1 = self._time_to_x(segment.end, width)
            if x1 < 0 or x0 > width:
                continue
            painter.fillRect(
                QRectF(x0, 0, max(x1 - x0, 1), 13), _c(segment_colour(segment.label), 150)
            )
            if x1 - x0 > 42:
                painter.setPen(_c(palette.fg, 210))
                font = painter.font()
                font.setPointSizeF(7.5)
                painter.setFont(font)
                painter.drawText(
                    QRectF(x0 + 3, 0, x1 - x0 - 4, 13),
                    Qt.AlignVCenter | Qt.AlignLeft,
                    segment.label,
                )

        top = 15
        body = height - top - 14
        middle = top + body / 2

        # -- waveform -------------------------------------------------------
        if self._peaks is None or self._peak_width != width or self.window > 0:
            if self.window > 0:
                a = max(0, int(start * self.sr))
                b = min(self.samples.shape[-1], int(end * self.sr))
                window_samples = (
                    self.samples[..., a:b] if b > a else self.samples[..., :1]
                )
                self._peaks = compute_peaks(window_samples, max(width, 1))
            else:
                self._peaks = compute_peaks(self.samples, max(width, 1))
            self._peak_width = width

        lows, highs = self._peaks
        scale = body / 2 * 0.94

        gradient = QLinearGradient(0, top, 0, top + body)
        gradient.setColorAt(0.0, _c(self.colour, 210))
        gradient.setColorAt(0.5, _c(self.colour, 255))
        gradient.setColorAt(1.0, _c(self.colour, 210))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(gradient))

        path = QPainterPath()
        path.moveTo(0, middle)
        for x in range(min(width, lows.size)):
            path.lineTo(x, middle - float(highs[x]) * scale)
        for x in range(min(width, lows.size) - 1, -1, -1):
            path.lineTo(x, middle - float(lows[x]) * scale)
        path.closeSubpath()
        painter.drawPath(path)

        # -- grid -----------------------------------------------------------
        if self.show_grid and self.beats.size:
            visible = self.beats[(self.beats >= start) & (self.beats <= end)]
            # Only draw beats when they are far enough apart to read.
            if visible.size and width / max(visible.size, 1) > 3:
                painter.setPen(QPen(_c(palette.muted, 60), 1))
                for beat in visible:
                    x = self._time_to_x(float(beat), width)
                    painter.drawLine(int(x), top, int(x), top + body)
            if self.downbeats.size:
                bars = self.downbeats[(self.downbeats >= start) & (self.downbeats <= end)]
                if bars.size and width / max(bars.size, 1) > 6:
                    painter.setPen(QPen(_c(palette.fg, 110), 1))
                    for bar in bars:
                        x = self._time_to_x(float(bar), width)
                        painter.drawLine(int(x), top, int(x), top + body)

        # -- cues -----------------------------------------------------------
        for cue in self.cues:
            x = self._time_to_x(cue.position, width)
            if x < -8 or x > width + 8:
                continue
            colour = _c(getattr(cue, "colour", palette.accent))
            painter.setPen(QPen(colour, 2))
            painter.drawLine(int(x), top, int(x), top + body)
            painter.setBrush(colour)
            painter.setPen(Qt.NoPen)
            painter.drawRect(QRectF(x, top, 13, 11))
            painter.setPen(_c(palette.bg))
            font = painter.font()
            font.setPointSizeF(7)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(
                QRectF(x, top, 13, 11), Qt.AlignCenter, str(cue.index + 1)
            )

        # -- playhead -------------------------------------------------------
        x = self._time_to_x(self.position, width)
        if -2 <= x <= width + 2:
            painter.setPen(QPen(_c("#ffffff"), 2))
            painter.drawLine(int(x), 0, int(x), height)

        # -- hover readout ---------------------------------------------------
        if self._hover_x >= 0:
            time = self._x_to_time(self._hover_x, width)
            painter.setPen(QPen(_c(palette.muted, 130), 1, Qt.DashLine))
            painter.drawLine(int(self._hover_x), 0, int(self._hover_x), height)
            painter.setPen(_c(palette.fg))
            font = painter.font()
            font.setPointSizeF(8)
            font.setBold(False)
            painter.setFont(font)
            painter.drawText(
                QPointF(min(self._hover_x + 5, width - 46), height - 3),
                f"{int(time // 60)}:{time % 60:04.1f}",
            )

        # -- time ruler ------------------------------------------------------
        painter.setPen(_c(palette.muted))
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)
        span = end - start
        step = 1.0 if span < 20 else (5.0 if span < 90 else (15.0 if span < 300 else 60.0))
        tick = (int(start / step) + 1) * step
        while tick < end:
            x = self._time_to_x(tick, width)
            painter.drawText(
                QPointF(x + 2, height - 3), f"{int(tick // 60)}:{int(tick % 60):02d}"
            )
            tick += step

    # -- interaction --------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.duration > 0:
            self.seeked.emit(self._x_to_time(event.position().x(), self.width()))

    def mouseMoveEvent(self, event) -> None:
        self._hover_x = event.position().x()
        self.update()

    def leaveEvent(self, event) -> None:
        self._hover_x = -1.0
        self.update()


# ---------------------------------------------------------------------------
# Arrangement timeline
# ---------------------------------------------------------------------------


class ArrangementView(QWidget):
    """The reconstructed project: one lane per track, clips laid out in bars.

    This is the view that answers "how was this put together" at a glance â€”
    the reason the program exists.
    """

    clip_clicked = Signal(str, str)  # track id, clip id
    seeked = Signal(float)  # beats

    LANE_HEIGHT = 30
    HEADER_WIDTH = 132
    RULER_HEIGHT = 20

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.project = None
        self.position_beats = 0.0
        self.pixels_per_bar = 26.0
        self.scroll_bars = 0.0
        self.setMinimumHeight(220)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._hover_lane = -1
        self._user_zoomed = False

    def set_project(self, project) -> None:
        self.project = project
        self._fit_to_width()
        self.updateGeometry()
        self.update()

    def _fit_to_width(self) -> None:
        """Scale so the whole track fills the available width."""
        if self.project is None or self.project.length_bars <= 0:
            return
        available = max(self.width() - self.HEADER_WIDTH, 200)
        self.pixels_per_bar = max(3.0, available / max(self.project.length_bars, 1))

    def resizeEvent(self, event) -> None:
        # Refit only while the user has not zoomed manually â€” otherwise a
        # window resize would throw away their chosen zoom level.
        if not self._user_zoomed:
            self._fit_to_width()
        super().resizeEvent(event)

    def set_position(self, beats: float) -> None:
        self.position_beats = beats
        self.update()

    def sizeHint(self):
        from PySide6.QtCore import QSize

        lanes = len(self.project.tracks) if self.project else 4
        return QSize(900, self.RULER_HEIGHT + lanes * self.LANE_HEIGHT + 10)

    def _bar_to_x(self, bar: float) -> float:
        return self.HEADER_WIDTH + (bar - self.scroll_bars) * self.pixels_per_bar

    def _x_to_bar(self, x: float) -> float:
        return self.scroll_bars + (x - self.HEADER_WIDTH) / max(self.pixels_per_bar, 1e-6)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        palette = self.palette_
        width, height = self.width(), self.height()
        painter.fillRect(self.rect(), _c(palette.bg))

        if self.project is None:
            painter.setPen(_c(palette.muted))
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "Analyse a track to see its reconstructed arrangement")
            return

        project = self.project
        beats_per_bar = project.beats_per_bar
        total_bars = max(project.length_bars, 1)

        # -- ruler ----------------------------------------------------------
        painter.fillRect(QRectF(0, 0, width, self.RULER_HEIGHT), _c(palette.panel))
        painter.setPen(_c(palette.muted))
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)

        # Label every 4th bar, or fewer when zoomed out.
        step = 4
        while self.pixels_per_bar * step < 34:
            step *= 2
        bar = 1
        while bar <= total_bars + 1:
            x = self._bar_to_x(bar - 1)
            if x > width:
                break
            if x >= self.HEADER_WIDTH - 1:
                painter.setPen(_c(palette.line))
                painter.drawLine(int(x), self.RULER_HEIGHT, int(x), height)
                painter.setPen(_c(palette.muted))
                painter.drawText(QPointF(x + 3, 13), str(bar))
            bar += step

        # -- section markers -------------------------------------------------
        for marker in project.markers:
            if marker.kind != "section":
                continue
            x = self._bar_to_x(marker.beat / beats_per_bar)
            if x < self.HEADER_WIDTH or x > width:
                continue
            label = marker.name.split(" (")[0]
            painter.fillRect(QRectF(x, 0, 2, self.RULER_HEIGHT), _c(segment_colour(label)))

        # -- lanes ------------------------------------------------------------
        y = self.RULER_HEIGHT
        for index, track in enumerate(project.tracks):
            lane_rect = QRectF(0, y, width, self.LANE_HEIGHT)
            if index == self._hover_lane:
                painter.fillRect(lane_rect, _c(palette.panel_alt))
            elif index % 2:
                painter.fillRect(lane_rect, _c(palette.panel, 90))

            colour = track.colour or role_colour(track.drum_kind or track.source_stem or "")

            # Header
            painter.fillRect(QRectF(0, y, self.HEADER_WIDTH, self.LANE_HEIGHT),
                             _c(palette.panel))
            painter.fillRect(QRectF(0, y, 3, self.LANE_HEIGHT), _c(colour))
            painter.setPen(_c(palette.fg))
            font.setPointSizeF(8.5)
            font.setBold(True)
            painter.setFont(font)
            metrics = QFontMetrics(font)
            name = metrics.elidedText(track.name, Qt.ElideRight, self.HEADER_WIDTH - 42)
            painter.drawText(QPointF(8, y + 13), name)

            painter.setPen(_c(palette.muted))
            font.setPointSizeF(7)
            font.setBold(False)
            painter.setFont(font)
            detail = (
                f"{track.note_count} notes" if track.note_count else f"{len(track.clips)} clips"
            )
            painter.drawText(QPointF(8, y + 24), detail)

            if track.devices:
                painter.setPen(_c(palette.accent))
                painter.drawText(
                    QPointF(self.HEADER_WIDTH - 34, y + 24), f"{len(track.devices)} fx"
                )

            # Clips
            for clip in track.clips:
                x0 = self._bar_to_x(clip.start / beats_per_bar)
                x1 = self._bar_to_x(clip.end / beats_per_bar)
                if x1 < self.HEADER_WIDTH or x0 > width:
                    continue
                x0 = max(x0, self.HEADER_WIDTH)
                rect = QRectF(x0, y + 3, max(x1 - x0, 2), self.LANE_HEIGHT - 6)

                painter.setPen(Qt.NoPen)
                painter.setBrush(_c(colour, 90))
                painter.drawRoundedRect(rect, 3, 3)
                painter.setPen(QPen(_c(colour, 220), 1))
                painter.setBrush(Qt.NoBrush)
                painter.drawRoundedRect(rect, 3, 3)

                # Note density inside the clip, so a lane reads as music.
                if clip.notes and rect.width() > 14:
                    pitches = [n.pitch for n in clip.notes]
                    low, high = min(pitches), max(pitches)
                    span = max(high - low, 1)
                    cycle = (
                        max((n.beat + n.length for n in clip.notes), default=clip.length)
                        if clip.loop else clip.length
                    )
                    cycle = max(cycle, 1e-6)
                    repeats = max(1, int(round(clip.length / cycle))) if clip.loop else 1
                    painter.setPen(QPen(_c(palette.fg, 190), 1))
                    for repeat in range(min(repeats, 64)):
                        offset = repeat * cycle
                        for note in clip.notes:
                            beat = offset + note.beat
                            if beat > clip.length:
                                break
                            nx = rect.left() + beat / clip.length * rect.width()
                            if nx > rect.right():
                                continue
                            ny = rect.bottom() - 2 - (note.pitch - low) / span * (
                                rect.height() - 5
                            )
                            length = max(
                                1.0, note.length / clip.length * rect.width()
                            )
                            painter.drawLine(
                                QPointF(nx, ny), QPointF(min(nx + length, rect.right()), ny)
                            )

                if clip.loop and rect.width() > 44:
                    painter.setPen(_c(palette.fg, 150))
                    font.setPointSizeF(6.5)
                    painter.setFont(font)
                    painter.drawText(QPointF(rect.left() + 3, rect.top() + 9), "loop")

            y += self.LANE_HEIGHT

        # -- playhead ---------------------------------------------------------
        x = self._bar_to_x(self.position_beats / beats_per_bar)
        if self.HEADER_WIDTH <= x <= width:
            painter.setPen(QPen(_c("#ffffff"), 2))
            painter.drawLine(int(x), 0, int(x), height)

    def mousePressEvent(self, event) -> None:
        if event.position().x() > self.HEADER_WIDTH and self.project:
            bar = self._x_to_bar(event.position().x())
            self.seeked.emit(bar * self.project.beats_per_bar)

    def mouseMoveEvent(self, event) -> None:
        lane = int((event.position().y() - self.RULER_HEIGHT) // self.LANE_HEIGHT)
        if lane != self._hover_lane:
            self._hover_lane = lane
            self.update()

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.ControlModifier:
            factor = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
            self.pixels_per_bar = float(np.clip(self.pixels_per_bar * factor, 3.0, 220.0))
            self._user_zoomed = True
        else:
            self.scroll_bars = max(
                0.0, self.scroll_bars - event.angleDelta().y() / 120 * 4
            )
        self.update()


# ---------------------------------------------------------------------------
# Note highway (learn mode)
# ---------------------------------------------------------------------------


class HighwayView(QWidget):
    """The falling-note view. Notes travel down; the strike line is near the bottom."""

    lane_hit = Signal(int)

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.highway = None
        self.setMinimumHeight(320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        #: Lane flashes, keyed by lane index â†’ remaining frames.
        self._flash: dict[int, int] = {}
        self._last_judgement: str = ""
        self._judgement_frames = 0

    def set_highway(self, highway) -> None:
        self.highway = highway
        self._flash.clear()
        self.update()

    def flash(self, lane: int, judgement: str = "") -> None:
        self._flash[lane] = 6
        if judgement:
            self._last_judgement = judgement
            self._judgement_frames = 26
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        palette = self.palette_
        width, height = self.width(), self.height()
        painter.fillRect(self.rect(), _c(palette.bg))

        if self.highway is None:
            painter.setPen(_c(palette.muted))
            painter.drawText(self.rect(), Qt.AlignCenter, "Pick a lesson to start")
            return

        highway = self.highway
        lanes = highway.lanes
        lane_width = width / max(lanes, 1)
        # The strike line sits low, leaving most of the height for approach â€”
        # the same layout every rhythm game converged on, because you need to
        # read ahead, not react.
        strike_y = height * 0.82

        # -- lanes ----------------------------------------------------------
        for lane in range(lanes):
            x = lane * lane_width
            colour = _c(palette.series[lane % len(palette.series)])
            if self._flash.get(lane, 0) > 0:
                painter.fillRect(QRectF(x, 0, lane_width, height), _c(colour.name(), 42))
                self._flash[lane] -= 1
            painter.setPen(QPen(_c(palette.line), 1))
            painter.drawLine(int(x), 0, int(x), height)

            label = highway.lane_map.get(lane, "")
            if label:
                painter.setPen(_c(palette.muted))
                font = painter.font()
                font.setPointSizeF(8)
                painter.setFont(font)
                painter.drawText(
                    QRectF(x, height - 22, lane_width, 20), Qt.AlignCenter, str(label)
                )

        # -- beat lines -----------------------------------------------------
        painter.setPen(QPen(_c(palette.line, 120), 1))
        beat = highway.seconds_per_beat
        if beat > 0:
            first = int(highway.position / beat) + 1
            for index in range(first, first + int(highway.lookahead_s / beat) + 2):
                time = index * beat
                progress = (time - highway.position) / highway.lookahead_s
                if 0 <= progress <= 1:
                    y = strike_y - progress * strike_y
                    is_bar = index % highway.beats_per_bar == 0
                    painter.setPen(QPen(_c(palette.line, 200 if is_bar else 90),
                                        2 if is_bar else 1))
                    painter.drawLine(0, int(y), width, int(y))

        # -- strike line ----------------------------------------------------
        painter.setPen(QPen(_c(palette.fg), 3))
        painter.drawLine(0, int(strike_y), width, int(strike_y))

        # -- notes ----------------------------------------------------------
        for note in highway.visible_notes():
            progress = note.position(highway.position, highway.lookahead_s)
            if progress > 1.05 or progress < -0.12:
                continue
            y = strike_y - progress * strike_y
            x = note.lane * lane_width
            colour = _c(palette.series[note.lane % len(palette.series)])

            if note.judged is not None:
                judged = note.judged.value
                if judged == "miss":
                    colour = _c(palette.bad, 120)
                else:
                    colour = _c(palette.good, 150)

            note_height = max(11.0, note.duration / max(highway.lookahead_s, 1e-6) * strike_y)
            note_height = min(note_height, strike_y * 0.4)
            rect = QRectF(x + 5, y - note_height, lane_width - 10, note_height)

            painter.setPen(Qt.NoPen)
            painter.setBrush(colour)
            painter.drawRoundedRect(rect, 5, 5)
            painter.setPen(QPen(_c(palette.fg, 90), 1))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rect, 5, 5)

            if rect.height() > 15 and lane_width > 46:
                painter.setPen(_c(palette.bg))
                font = painter.font()
                font.setPointSizeF(8)
                font.setBold(True)
                painter.setFont(font)
                painter.drawText(rect, Qt.AlignCenter, note.label[:9])

        # -- HUD ------------------------------------------------------------
        painter.setPen(_c(palette.fg))
        font = painter.font()
        font.setPointSizeF(11)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(QPointF(10, 22), f"{highway.score}")
        painter.setPen(_c(palette.muted))
        font.setPointSizeF(8)
        font.setBold(False)
        painter.setFont(font)
        painter.drawText(QPointF(10, 36), "score")

        if highway.combo >= 3:
            painter.setPen(_c(palette.accent))
            font.setPointSizeF(13)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(QRectF(width - 96, 8, 88, 24), Qt.AlignRight,
                             f"{highway.combo}x")

        painter.setPen(_c(palette.muted))
        font.setPointSizeF(8)
        font.setBold(False)
        painter.setFont(font)
        painter.drawText(
            QRectF(0, 6, width, 16), Qt.AlignCenter,
            f"bar {highway.current_bar()}   Â·   {highway.step.title}",
        )

        if self._judgement_frames > 0:
            self._judgement_frames -= 1
            colours = {
                "perfect": palette.good, "good": palette.accent,
                "ok": palette.warn, "miss": palette.bad,
            }
            painter.setPen(_c(colours.get(self._last_judgement, palette.fg),
                              int(255 * self._judgement_frames / 26)))
            font.setPointSizeF(17)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(
                QRectF(0, strike_y - 58, width, 34), Qt.AlignCenter,
                self._last_judgement.upper(),
            )

    def keyPressEvent(self, event) -> None:
        # Home-row keys map to lanes, as in every rhythm game.
        keys = [Qt.Key_A, Qt.Key_S, Qt.Key_D, Qt.Key_F, Qt.Key_G, Qt.Key_H, Qt.Key_J, Qt.Key_K]
        if event.isAutoRepeat():
            return
        if event.key() in keys:
            self.lane_hit.emit(keys.index(event.key()))
        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:
        if self.highway is None:
            return
        lane = int(event.position().x() / (self.width() / max(self.highway.lanes, 1)))
        self.lane_hit.emit(int(np.clip(lane, 0, self.highway.lanes - 1)))


# ---------------------------------------------------------------------------
# Meters
# ---------------------------------------------------------------------------


class LevelMeter(QWidget):
    """Vertical peak meter with a peak-hold marker."""

    def __init__(self, parent=None, palette: Palette = MIDNIGHT, *, horizontal: bool = False) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.horizontal = horizontal
        self.level_db = -90.0
        self._hold_db = -90.0
        self._hold_frames = 0
        if horizontal:
            self.setMinimumHeight(11)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        else:
            self.setMinimumWidth(13)
            self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)

    def set_level(self, db: float) -> None:
        self.level_db = db
        if db > self._hold_db or self._hold_frames <= 0:
            self._hold_db = db
            self._hold_frames = 34
        else:
            self._hold_frames -= 1
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        palette = self.palette_
        painter.fillRect(self.rect(), _c(palette.panel_alt))

        def to_fraction(db: float) -> float:
            return float(np.clip((db + 60.0) / 60.0, 0.0, 1.0))

        fraction = to_fraction(self.level_db)
        colour = (
            palette.bad if self.level_db > -1.0
            else palette.warn if self.level_db > -6.0
            else palette.good
        )

        if self.horizontal:
            painter.fillRect(
                QRectF(0, 0, self.width() * fraction, self.height()), _c(colour)
            )
            hold = to_fraction(self._hold_db) * self.width()
            painter.fillRect(QRectF(hold - 1, 0, 2, self.height()), _c(palette.fg))
        else:
            height = self.height() * fraction
            painter.fillRect(
                QRectF(0, self.height() - height, self.width(), height), _c(colour)
            )
            hold = self.height() - to_fraction(self._hold_db) * self.height()
            painter.fillRect(QRectF(0, hold - 1, self.width(), 2), _c(palette.fg))

            # -6 dBFS reference mark.
            mark = self.height() - to_fraction(-6.0) * self.height()
            painter.setPen(_c(palette.muted, 130))
            painter.drawLine(0, int(mark), self.width(), int(mark))


class JogWheel(QWidget):
    """Circular platter showing playback position and beat phase."""

    scratched = Signal(float)

    def __init__(self, parent=None, palette: Palette = MIDNIGHT, colour: str | None = None) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.colour = colour or palette.accent
        self.angle = 0.0
        self.beat_phase = 0.0
        self.playing = False
        self.setMinimumSize(104, 104)
        self._drag_from: float | None = None

    def set_state(self, position: float, beat_phase: float, playing: bool) -> None:
        self.angle = (position * 1.8) % 360.0
        self.beat_phase = beat_phase
        self.playing = playing
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        palette = self.palette_
        size = min(self.width(), self.height()) - 6
        rect = QRectF(
            (self.width() - size) / 2, (self.height() - size) / 2, size, size
        )

        painter.setPen(QPen(_c(palette.line), 2))
        painter.setBrush(_c(palette.panel_alt))
        painter.drawEllipse(rect)

        # Beat ring: fills over each beat, so phase is readable at a glance.
        painter.setPen(QPen(_c(self.colour, 190), 4))
        painter.drawArc(
            rect.adjusted(5, 5, -5, -5), 90 * 16, -int(self.beat_phase * 360 * 16)
        )

        # Position marker.
        painter.setPen(QPen(_c(palette.fg), 3))
        centre = rect.center()
        radius = size / 2 - 12
        radians = np.radians(self.angle - 90)
        painter.drawLine(
            centre,
            QPointF(
                centre.x() + radius * float(np.cos(radians)),
                centre.y() + radius * float(np.sin(radians)),
            ),
        )

        painter.setBrush(_c(palette.accent if self.playing else palette.muted))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(centre, 6, 6)

    def mousePressEvent(self, event) -> None:
        self._drag_from = event.position().x()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_from is not None:
            delta = event.position().x() - self._drag_from
            self._drag_from = event.position().x()
            self.scratched.emit(delta / 90.0)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_from = None


# ---------------------------------------------------------------------------
# Piano roll
# ---------------------------------------------------------------------------


class PianoRollView(QWidget):
    """Transcribed notes, with a keyboard down the left edge."""

    KEY_WIDTH = 30

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.parts: dict = {}
        self.duration = 1.0
        self.position = 0.0
        self.pixels_per_second = 42.0
        self.setMinimumHeight(200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_parts(self, parts: dict, duration: float) -> None:
        self.parts = parts or {}
        self.duration = max(duration, 1.0)
        self.update()

    def set_position(self, seconds: float) -> None:
        self.position = seconds
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        palette = self.palette_
        painter.fillRect(self.rect(), _c(palette.panel))

        notes = [n for part in self.parts.values() for n in part.notes]
        if not notes:
            painter.setPen(_c(palette.muted))
            painter.drawText(self.rect(), Qt.AlignCenter, "no transcribed notes")
            return

        low = max(0, min(n.pitch for n in notes) - 2)
        high = min(127, max(n.pitch for n in notes) + 2)
        span = max(high - low, 1)
        row = self.height() / span

        # Keyboard strip: black keys shaded, so pitch is readable.
        black = {1, 3, 6, 8, 10}
        for pitch in range(low, high):
            y = self.height() - (pitch - low + 1) * row
            is_black = pitch % 12 in black
            painter.fillRect(
                QRectF(0, y, self.KEY_WIDTH, row),
                _c(palette.panel_alt if is_black else palette.panel),
            )
            painter.setPen(_c(palette.line, 80))
            painter.drawLine(0, int(y), self.width(), int(y))
            if pitch % 12 == 0 and row > 7:
                painter.setPen(_c(palette.muted))
                font = painter.font()
                font.setPointSizeF(6.5)
                painter.setFont(font)
                painter.drawText(QPointF(3, y + row - 1), f"C{pitch // 12 - 1}")

        visible = (self.width() - self.KEY_WIDTH) / max(self.pixels_per_second, 1e-6)
        start = max(0.0, self.position - visible * 0.3)

        painter.setPen(Qt.NoPen)
        for index, (_name, part) in enumerate(self.parts.items()):
            colour = _c(role_colour(part.role) if part.role != "unknown" else
                        palette.series[index % len(palette.series)])
            for note in part.notes:
                if note.end < start or note.start > start + visible:
                    continue
                x = self.KEY_WIDTH + (note.start - start) * self.pixels_per_second
                width = max(2.0, note.duration * self.pixels_per_second)
                y = self.height() - (note.pitch - low + 1) * row
                colour.setAlpha(int(90 + 165 * min(note.velocity / 127, 1.0)))
                painter.setBrush(colour)
                painter.drawRoundedRect(QRectF(x, y + 1, width, max(row - 2, 2)), 2, 2)

        x = self.KEY_WIDTH + (self.position - start) * self.pixels_per_second
        painter.setPen(QPen(_c("#ffffff"), 2))
        painter.drawLine(int(x), 0, int(x), self.height())

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.pixels_per_second = float(np.clip(self.pixels_per_second * factor, 4.0, 400.0))
        self.update()


# ---------------------------------------------------------------------------
# Step sequencer (drum pattern)
# ---------------------------------------------------------------------------


class StepGridView(QWidget):
    """The extracted one-bar drum pattern as a step grid."""

    def __init__(self, parent=None, palette: Palette = MIDNIGHT) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.patterns: dict[str, list[float]] = {}
        self.steps = 16
        self.current_step = -1
        self.setMinimumHeight(130)

    def set_patterns(self, patterns: dict, steps: int = 16) -> None:
        self.patterns = {
            k: v for k, v in (patterns or {}).items() if any(x > 0.05 for x in v)
        }
        self.steps = steps
        self.setMinimumHeight(max(70, 22 * len(self.patterns) + 22))
        self.update()

    def set_step(self, step: int) -> None:
        if step != self.current_step:
            self.current_step = step
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        palette = self.palette_
        painter.fillRect(self.rect(), _c(palette.panel))

        if not self.patterns:
            painter.setPen(_c(palette.muted))
            painter.drawText(self.rect(), Qt.AlignCenter, "no drum pattern")
            return

        label_width = 82
        cell_width = (self.width() - label_width - 6) / max(self.steps, 1)
        row = 21

        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)

        for index, (kind, pattern) in enumerate(self.patterns.items()):
            y = 18 + index * row
            painter.setPen(_c(palette.fg))
            painter.drawText(QPointF(6, y + 14), kind.replace("_", " ")[:13])

            for step in range(min(self.steps, len(pattern))):
                x = label_width + step * cell_width
                rect = QRectF(x + 1, y + 2, cell_width - 2, row - 6)
                value = pattern[step]
                if value > 0.05:
                    colour = _c(role_colour(kind), int(80 + 175 * min(value, 1.0)))
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(colour)
                    painter.drawRoundedRect(rect, 2, 2)
                else:
                    painter.setPen(QPen(_c(palette.line), 1))
                    painter.setBrush(_c(palette.panel_alt))
                    painter.drawRoundedRect(rect, 2, 2)

                if step == self.current_step:
                    painter.setPen(QPen(_c(palette.fg), 2))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawRoundedRect(rect, 2, 2)

        # Beat numbers.
        painter.setPen(_c(palette.muted))
        for step in range(0, self.steps, 4):
            x = label_width + step * cell_width
            painter.drawText(QPointF(x + 3, 13), str(step // 4 + 1))
