"""The mixer: EQ, filter, crossfader, master chain.

Everything here runs inside the audio callback, so the constraints are the
same as the deck's: no allocation, no exceptions, smoothed parameter changes.

The EQ is a three-band Baxandall-style arrangement built from RBJ shelving and
peaking biquads, with stateful filters kept per channel so a knob turn does
not reset the filter memory and click.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from retrack.audio.dsp import BiquadState, biquad_coeffs, lin_to_db
from retrack.logging_setup import get_logger

log = get_logger(__name__)


def crossfader_gains(position: float, curve: str = "smooth") -> tuple[float, float]:
    """Gains for channels A and B. *position* is -1 (full A) to +1 (full B).

    The three curves match what hardware mixers offer, and the difference is
    not cosmetic:

    * **sharp** — a hard cut used for scratching, where you want silence off
      the edge of the fader travel.
    * **smooth** — a gentle equal-gain blend for long transitions.
    * **constant_power** — sine/cosine law, which keeps *perceived* loudness
      constant through the crossover. Equal-gain blending dips by 3 dB in the
      middle, which is audible on a big system.
    """
    x = float(np.clip(position, -1.0, 1.0))
    normalized = (x + 1.0) / 2.0  # 0 = A, 1 = B

    if curve == "sharp":
        # Full level except in a narrow band at each end.
        a = 1.0 if normalized < 0.92 else max(0.0, (1.0 - normalized) / 0.08)
        b = 1.0 if normalized > 0.08 else max(0.0, normalized / 0.08)
        return float(a), float(b)
    if curve == "constant_power":
        angle = normalized * (np.pi / 2.0)
        return float(np.cos(angle)), float(np.sin(angle))
    return float(1.0 - normalized), float(normalized)


@dataclass(slots=True)
class ChannelStrip:
    """Per-deck processing: EQ, filter, gain, cue."""

    channel_id: int
    sr: int = 44100
    channels: int = 2

    low_gain: float = 1.0
    mid_gain: float = 1.0
    high_gain: float = 1.0
    #: -1 = full low-pass, 0 = bypass, +1 = full high-pass.
    filter_position: float = 0.0
    fader: float = 1.0
    cue: bool = False
    assign: str = "A"  # A | B | thru

    _low: BiquadState | None = field(default=None, repr=False)
    _mid: BiquadState | None = field(default=None, repr=False)
    _high: BiquadState | None = field(default=None, repr=False)
    _filter: BiquadState | None = field(default=None, repr=False)
    _last_eq: tuple = field(default=(), repr=False)
    _last_filter: float = field(default=0.0, repr=False)
    _current_fader: float = field(default=1.0, repr=False)
    _peak: float = field(default=0.0, repr=False)

    def __post_init__(self) -> None:
        self._rebuild_eq(force=True)
        self._rebuild_filter(force=True)

    # -- coefficient updates ------------------------------------------------
    def _rebuild_eq(self, *, force: bool = False) -> None:
        state = (round(self.low_gain, 4), round(self.mid_gain, 4), round(self.high_gain, 4))
        if not force and state == self._last_eq:
            return
        self._last_eq = state

        def to_db(gain: float) -> float:
            # A DJ EQ kills to silence at zero, not to -12 dB.
            return -60.0 if gain <= 1e-4 else float(lin_to_db(gain))

        b, a = biquad_coeffs("lowshelf", self.sr, 220.0, 0.707, to_db(self.low_gain))
        if self._low is None:
            self._low = BiquadState(b, a, self.channels)
        else:
            self._low.set_coeffs(b, a)

        b, a = biquad_coeffs("peaking", self.sr, 1100.0, 0.9, to_db(self.mid_gain))
        if self._mid is None:
            self._mid = BiquadState(b, a, self.channels)
        else:
            self._mid.set_coeffs(b, a)

        b, a = biquad_coeffs("highshelf", self.sr, 3400.0, 0.707, to_db(self.high_gain))
        if self._high is None:
            self._high = BiquadState(b, a, self.channels)
        else:
            self._high.set_coeffs(b, a)

    def _rebuild_filter(self, *, force: bool = False) -> None:
        position = round(self.filter_position, 4)
        if not force and abs(position - self._last_filter) < 1e-4:
            return
        self._last_filter = position

        if abs(position) < 0.02:
            self._filter = None
            return

        nyquist = self.sr * 0.45
        if position < 0:
            # Low-pass sweeping down from 20 kHz to 60 Hz, exponentially so the
            # knob feels linear to the ear.
            cutoff = 60.0 * (nyquist / 60.0) ** (1.0 + position)
            b, a = biquad_coeffs("lowpass", self.sr, cutoff, 1.1)
        else:
            cutoff = 30.0 * (nyquist / 30.0) ** position
            b, a = biquad_coeffs("highpass", self.sr, cutoff, 1.1)

        if self._filter is None:
            self._filter = BiquadState(b, a, self.channels)
        else:
            self._filter.set_coeffs(b, a)

    # -- processing ---------------------------------------------------------
    def process(self, block: np.ndarray) -> np.ndarray:
        self._rebuild_eq()
        self._rebuild_filter()

        out = block
        if self._low is not None:
            out = self._low.process(out)
        if self._mid is not None:
            out = self._mid.process(out)
        if self._high is not None:
            out = self._high.process(out)
        if self._filter is not None:
            out = self._filter.process(out)

        frames = out.shape[1]
        if abs(self.fader - self._current_fader) > 1e-6 and frames > 1:
            ramp = np.linspace(self._current_fader, self.fader, frames, dtype=np.float32)
            out = out * ramp
            self._current_fader = self.fader
        else:
            out = out * self._current_fader

        peak = float(np.max(np.abs(out))) if out.size else 0.0
        # Peak meter with a fast attack and a slow release, as hardware does.
        self._peak = max(peak, self._peak * 0.86)
        return out

    @property
    def peak_db(self) -> float:
        return float(lin_to_db(self._peak))

    def reset(self) -> None:
        for state in (self._low, self._mid, self._high, self._filter):
            if state is not None:
                state.reset()
        self._peak = 0.0


class Mixer:
    """The master section: channel strips, crossfader, master limiter."""

    def __init__(self, channel_count: int = 4, sr: int = 44100, channels: int = 2) -> None:
        self.sr = sr
        self.channels = channels
        self.strips = [ChannelStrip(i, sr, channels) for i in range(channel_count)]

        self.crossfader = 0.0
        self.crossfader_curve = "smooth"
        self.master_gain = 1.0
        self.booth_gain = 1.0
        self.cue_mix = 0.5  # 0 = cue only, 1 = master only
        self.limiter_ceiling = 10 ** (-0.3 / 20.0)
        self.limiter_enabled = True

        self._master_peak = 0.0
        self._limiter_gain = 1.0
        self._clip_events = 0

    def strip(self, index: int) -> ChannelStrip:
        return self.strips[index]

    def process(self, blocks: dict[int, np.ndarray], frames: int) -> tuple[np.ndarray, np.ndarray]:
        """Mix the deck blocks. Returns ``(master, cue)``."""
        master = np.zeros((self.channels, frames), dtype=np.float32)
        cue = np.zeros((self.channels, frames), dtype=np.float32)

        gain_a, gain_b = crossfader_gains(self.crossfader, self.crossfader_curve)

        for index, strip in enumerate(self.strips):
            block = blocks.get(index)
            if block is None or block.size == 0:
                continue
            if block.shape[1] != frames:
                fitted = np.zeros((self.channels, frames), dtype=np.float32)
                take = min(frames, block.shape[1])
                fitted[:, :take] = block[: self.channels, :take]
                block = fitted

            processed = strip.process(block)

            if strip.cue:
                cue += processed

            if strip.assign == "A":
                master += processed * gain_a
            elif strip.assign == "B":
                master += processed * gain_b
            else:
                master += processed

        master *= self.master_gain

        if self.limiter_enabled:
            master = self._limit(master)

        self._master_peak = max(
            float(np.max(np.abs(master))) if master.size else 0.0, self._master_peak * 0.86
        )

        # Cue bus blends the monitor with the master, as on a real mixer.
        cue_out = cue * (1.0 - self.cue_mix) + master * self.cue_mix
        return master, cue_out

    #: Gain reduction reaches its target within this many samples (~0.7 ms at
    #: 44.1 kHz). Long enough not to click, short enough to catch a transient.
    _ATTACK_SAMPLES = 32

    def _limit(self, block: np.ndarray) -> np.ndarray:
        """Brickwall limiter with a fast attack and a safety clip.

        This is the last thing between the mix and the PA, so it has to hold
        the ceiling unconditionally.

        Two details matter. First, gain reduction ramps over ~32 samples, not
        over the whole block: ramping across the block means the first samples
        are still multiplied by the *old* gain, so the leading edge of a
        transient passes through unlimited — exactly the sample that needed
        limiting. Second, a hard clip backs the limiter up. Between blocks the
        peak can rise faster than any finite attack can follow, and a limiter
        that "usually" holds the ceiling is not a limiter.
        """
        peak = float(np.max(np.abs(block))) if block.size else 0.0
        frames = block.shape[1]

        if peak <= self.limiter_ceiling:
            # Release: recover toward unity gently so the level does not pump.
            if self._limiter_gain >= 0.999:
                self._limiter_gain = 1.0
                return block
            target = min(1.0, self._limiter_gain * 1.02)
            ramp = np.linspace(self._limiter_gain, target, frames, dtype=np.float32)
            self._limiter_gain = target
            return (block * ramp).astype(np.float32)

        self._clip_events += 1
        target = self.limiter_ceiling / peak

        gain = np.full(frames, target, dtype=np.float32)
        attack = min(self._ATTACK_SAMPLES, frames)
        gain[:attack] = np.linspace(self._limiter_gain, target, attack, dtype=np.float32)
        self._limiter_gain = target

        out = block * gain
        return np.clip(out, -self.limiter_ceiling, self.limiter_ceiling).astype(np.float32)

    @property
    def master_peak_db(self) -> float:
        return float(lin_to_db(self._master_peak))

    @property
    def gain_reduction_db(self) -> float:
        return float(lin_to_db(self._limiter_gain))

    def status(self) -> dict:
        return {
            "crossfader": round(self.crossfader, 3),
            "curve": self.crossfader_curve,
            "master_gain": round(self.master_gain, 3),
            "master_peak_db": round(self.master_peak_db, 1),
            "gain_reduction_db": round(self.gain_reduction_db, 2),
            "limiter_events": self._clip_events,
            "channels": [
                {
                    "id": strip.channel_id,
                    "fader": round(strip.fader, 3),
                    "eq": {
                        "low": round(strip.low_gain, 3),
                        "mid": round(strip.mid_gain, 3),
                        "high": round(strip.high_gain, 3),
                    },
                    "filter": round(strip.filter_position, 3),
                    "assign": strip.assign,
                    "cue": strip.cue,
                    "peak_db": round(strip.peak_db, 1),
                }
                for strip in self.strips
            ],
        }

    def reset(self) -> None:
        for strip in self.strips:
            strip.reset()
        self._limiter_gain = 1.0
        self._master_peak = 0.0
