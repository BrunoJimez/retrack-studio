"""MIDI I/O: reading a controller and lighting its LEDs.

Input runs on its own thread and pushes decoded actions into a queue, so a
slow UI never blocks MIDI and a MIDI burst never stalls the UI. Output is used
for LED feedback and for MIDI clock, which lets RETRACK act as the tempo
master for external gear.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from retrack.hardware.controllers import Binding, ControllerMapping
from retrack.logging_setup import get_logger
from retrack.system import deps

log = get_logger(__name__)


@dataclass(slots=True)
class ControlEvent:
    """A decoded controller action."""

    action: str
    #: Normalised 0-1 for absolute controls, ±n for relative, 1/0 for triggers.
    value: float
    deck: int | None
    binding: Binding | None
    raw: str = ""
    timestamp: float = 0.0


def decode_relative(value: int, style: str = "twos_complement") -> float:
    """Turn a relative-encoder value into a signed delta.

    There is no standard for this and every vendor picked differently, which
    is why jog wheels behave strangely in software that assumes one encoding.
    The three that cover nearly everything:

    * **two's complement** — 1..63 forward, 65..127 backward (Pioneer, most).
    * **binary offset** — centred on 64.
    * **signed bit** — bit 6 is direction, low bits are magnitude.
    """
    if style == "binary_offset":
        return float(value - 64)
    if style == "signed_bit":
        magnitude = value & 0x3F
        return float(magnitude if value & 0x40 else -magnitude)
    return float(value if value < 64 else value - 128)


class MidiController:
    """One connected controller: decodes input, sends LED feedback."""

    def __init__(
        self,
        port_name: str,
        mapping: ControllerMapping,
        *,
        output_port: str | None = None,
        queue_size: int = 512,
    ) -> None:
        self.port_name = port_name
        self.mapping = mapping
        self.output_port_name = output_port or port_name

        self.events: queue.Queue[ControlEvent] = queue.Queue(maxsize=queue_size)
        self._input = None
        self._output = None
        self._thread: threading.Thread | None = None
        self._running = False
        #: Set during MIDI learn; receives every raw message instead of decoding.
        self._learn_callback: Callable[[str, int, int, int], None] | None = None
        self._toggle_state: dict[str, bool] = {}
        self.messages_received = 0
        self.messages_dropped = 0

    # -- lifecycle ----------------------------------------------------------
    def open(self) -> bool:
        if not deps.has("rtmidi"):
            log.warning(
                'MIDI needs python-rtmidi. Install with: pip install -e ".[live]"'
            )
            return False
        try:
            import mido

            self._input = mido.open_input(self.port_name)
        except Exception as exc:
            log.error("could not open MIDI input '%s': %s", self.port_name, exc)
            return False

        try:
            import mido

            outputs = mido.get_output_names()
            match = next((o for o in outputs if self.output_port_name in o), None)
            if match:
                self._output = mido.open_output(match)
                log.info("MIDI output open for LED feedback: %s", match)
        except Exception as exc:
            log.debug("no MIDI output for feedback: %s", exc)

        self._running = True
        self._thread = threading.Thread(
            target=self._pump, name=f"midi-{self.port_name[:16]}", daemon=True
        )
        self._thread.start()
        log.info("MIDI controller connected: %s (mapping '%s')", self.port_name, self.mapping.name)
        return True

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        for port in (self._input, self._output):
            if port is not None:
                try:
                    port.close()
                except Exception:
                    pass
        self._input = self._output = None

    @property
    def connected(self) -> bool:
        return self._input is not None and self._running

    # -- input --------------------------------------------------------------
    def _pump(self) -> None:
        assert self._input is not None
        for message in self._input:
            if not self._running:
                break
            self.messages_received += 1
            try:
                self._handle(message)
            except Exception as exc:
                log.debug("MIDI decode error: %s", exc)

    def _handle(self, message) -> None:
        kind = message.type
        if kind == "note_on" and getattr(message, "velocity", 0) == 0:
            kind = "note_off"

        if kind in ("note_on", "note_off"):
            control_kind, number = "note", message.note
            value = float(getattr(message, "velocity", 0)) / 127.0
        elif kind == "control_change":
            control_kind, number = "cc", message.control
            value = float(message.value)
        elif kind == "pitchwheel":
            control_kind, number = "pitchwheel", 0
            value = (message.pitch + 8192) / 16383.0
        else:
            return

        channel = getattr(message, "channel", 0)

        if self._learn_callback is not None:
            self._learn_callback(control_kind, channel, number, int(value * 127))
            return

        binding = self.mapping.lookup(control_kind, channel, number)
        if binding is None:
            return

        if binding.mode == "trigger":
            if kind == "note_off":
                return
            output = 1.0
        elif binding.mode == "toggle":
            if kind == "note_off":
                return
            state = not self._toggle_state.get(binding.action, False)
            self._toggle_state[binding.action] = state
            output = 1.0 if state else 0.0
        elif binding.mode == "relative":
            output = decode_relative(int(value), binding.relative_style) * binding.scale
        else:  # absolute
            output = (value / 127.0) if control_kind == "cc" else value
            if binding.invert:
                output = 1.0 - output
            output *= binding.scale

        event = ControlEvent(
            action=binding.action,
            value=output,
            deck=binding.deck,
            binding=binding,
            raw=f"{control_kind} ch{channel} #{number}",
            timestamp=time.perf_counter(),
        )
        try:
            self.events.put_nowait(event)
        except queue.Full:
            # Dropping is correct: a stale jog-wheel event is worse than none.
            self.messages_dropped += 1

    def poll(self, limit: int = 64) -> list[ControlEvent]:
        """Drain pending events. Call once per UI frame."""
        out: list[ControlEvent] = []
        for _ in range(limit):
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                break
        return out

    # -- MIDI learn ---------------------------------------------------------
    def start_learn(self, callback: Callable[[str, int, int, int], None]) -> None:
        self._learn_callback = callback

    def stop_learn(self) -> None:
        self._learn_callback = None

    def learn_binding(self, action: str, deck: int | None, timeout: float = 8.0) -> Binding | None:
        """Block until the user touches a control, then bind it to *action*."""
        captured: list[tuple[str, int, int, int]] = []
        self.start_learn(lambda *args: captured.append(args))
        deadline = time.time() + timeout
        while time.time() < deadline and not captured:
            time.sleep(0.02)
        self.stop_learn()
        if not captured:
            return None

        kind, channel, number, value = captured[0]
        mode = "absolute" if kind == "cc" else "trigger"
        binding = Binding(action, kind, channel, number, deck, mode)
        self.mapping.add(binding)
        log.info("learned: %s -> %s ch%d #%d", action, kind, channel, number)
        return binding

    # -- output -------------------------------------------------------------
    def set_led(self, action: str, on: bool, *, deck: int | None = None) -> None:
        """Light or clear the LED under a bound control."""
        if self._output is None:
            return
        binding = next(
            (
                b for b in self.mapping.bindings
                if b.action == action and b.feedback and (deck is None or b.deck == deck)
            ),
            None,
        )
        if binding is None:
            return
        try:
            import mido

            if binding.kind == "note":
                message = mido.Message(
                    "note_on", channel=binding.channel, note=binding.number,
                    velocity=127 if on else 0,
                )
            else:
                message = mido.Message(
                    "control_change", channel=binding.channel, control=binding.number,
                    value=127 if on else 0,
                )
            self._output.send(message)
        except Exception as exc:
            log.debug("LED feedback failed: %s", exc)

    def all_leds_off(self) -> None:
        for binding in self.mapping.bindings:
            if binding.feedback:
                self.set_led(binding.action, False, deck=binding.deck)

    def status(self) -> dict:
        return {
            "port": self.port_name,
            "mapping": self.mapping.name,
            "connected": self.connected,
            "feedback": self._output is not None,
            "received": self.messages_received,
            "dropped": self.messages_dropped,
            "queued": self.events.qsize(),
        }


# ---------------------------------------------------------------------------
# MIDI clock
# ---------------------------------------------------------------------------


class MidiClock:
    """Send MIDI beat clock so external gear follows RETRACK's tempo.

    The MIDI spec defines 24 clock pulses per quarter note. Timing is done
    against a monotonic clock with drift correction rather than by sleeping a
    fixed interval, because accumulated sleep error would slide the tempo of
    anything downstream.
    """

    PPQN = 24

    def __init__(self, port_name: str) -> None:
        self.port_name = port_name
        self._output = None
        self._thread: threading.Thread | None = None
        self._running = False
        self.bpm = 120.0
        self._pulses = 0

    def start(self, bpm: float = 120.0) -> bool:
        if not deps.has("rtmidi"):
            return False
        try:
            import mido

            self._output = mido.open_output(self.port_name)
        except Exception as exc:
            log.error("could not open MIDI clock output: %s", exc)
            return False

        self.bpm = bpm
        self._running = True
        self._thread = threading.Thread(target=self._run, name="midi-clock", daemon=True)
        self._thread.start()
        log.info("MIDI clock running on %s at %.2f BPM", self.port_name, bpm)
        return True

    def _run(self) -> None:
        import mido

        assert self._output is not None
        clock = mido.Message("clock")
        self._output.send(mido.Message("start"))

        origin = time.perf_counter()
        self._pulses = 0
        while self._running:
            interval = 60.0 / max(self.bpm, 1e-6) / self.PPQN
            # Schedule against the origin, so a late pulse does not shift
            # every pulse after it.
            target = origin + self._pulses * interval
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -interval * 4:
                # Fell badly behind (system stall): resynchronise the origin
                # rather than firing a burst of catch-up pulses.
                origin = time.perf_counter()
                self._pulses = 0
                continue
            try:
                self._output.send(clock)
            except Exception:
                break
            self._pulses += 1

        try:
            self._output.send(mido.Message("stop"))
        except Exception:
            pass

    def set_bpm(self, bpm: float) -> None:
        self.bpm = max(20.0, min(300.0, bpm))

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._output is not None:
            try:
                self._output.close()
            except Exception:
                pass
            self._output = None


def list_ports() -> tuple[list[str], list[str]]:
    """``(inputs, outputs)``."""
    if not deps.has("rtmidi"):
        return [], []
    try:
        import mido

        return list(mido.get_input_names()), list(mido.get_output_names())
    except Exception as exc:
        log.debug("could not list MIDI ports: %s", exc)
        return [], []
