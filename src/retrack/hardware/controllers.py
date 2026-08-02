"""DJ controller support: device database, MIDI mapping and compatibility.

RETRACK speaks generic MIDI, which is what the overwhelming majority of DJ
controllers send. A mapping is a JSON file describing what each control does;
several common layouts ship with the program, an unknown device falls back to
a generic mapping, and a learn mode lets the user assign anything by touching
it.

The compatibility report is the practical part: plug something in and the
program tells you what will work, what will not, and why — before you find out
at a gig.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from retrack.logging_setup import get_logger
from retrack.system import deps

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Device knowledge base
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KnownDevice:
    """What we know about a controller family."""

    name: str
    vendor: str
    #: Substrings matched case-insensitively against the MIDI port name.
    port_patterns: tuple[str, ...]
    protocol: str  # midi | hid | midi+audio
    decks: int
    #: Does it have a built-in audio interface?
    audio_interface: bool
    #: Support level: full | good | partial | basic | unsupported
    support: str
    mapping: str | None = None
    notes: str = ""


#: Controllers RETRACK recognises. Support levels reflect what a *generic MIDI*
#: host can do with them, not what the vendor's own software does.
#:
#: Anything sending standard MIDI works at least at "basic". Devices marked
#: "partial" use HID rather than MIDI for some controls (jog wheels especially),
#: and those controls will not respond until HID support lands.
KNOWN_DEVICES: tuple[KnownDevice, ...] = (
    KnownDevice(
        "DDJ-FLX4", "Pioneer DJ / AlphaTheta", ("ddj-flx4", "ddj flx4"), "midi+audio", 2, True,
        "good", "pioneer_ddj_generic",
        "Class-compliant MIDI on Windows. The built-in soundcard works as a normal "
        "output device; select it in the audio settings for proper cue monitoring.",
    ),
    KnownDevice(
        "DDJ-400 / DDJ-SB3", "Pioneer DJ", ("ddj-400", "ddj-sb3", "ddj-200"), "midi+audio", 2, True,
        "good", "pioneer_ddj_generic",
        "Standard MIDI. Jog wheels send relative CC and work for nudging and scratching.",
    ),
    KnownDevice(
        "DDJ-1000 / DDJ-800", "Pioneer DJ", ("ddj-1000", "ddj-800", "ddj-rev"), "midi+audio", 4, True,
        "partial", "pioneer_ddj_generic",
        "Transport, EQ and faders map over MIDI. The jog displays and the on-jog "
        "artwork are vendor-specific and stay dark.",
    ),
    KnownDevice(
        "CDJ-2000NXS2 / CDJ-3000", "Pioneer DJ", ("cdj-2000", "cdj-3000", "cdj-900"), "midi", 1, False,
        "partial", "pioneer_cdj_generic",
        "Works in MIDI mode. PRO DJ LINK, USB export and the waveform display are "
        "proprietary and unavailable. Use the rekordbox XML export to carry cues over.",
    ),
    KnownDevice(
        "Traktor Kontrol S2 / S3", "Native Instruments", ("kontrol s2", "kontrol s3", "traktor kontrol"),
        "midi+audio", 2, True, "partial", "generic_2deck",
        "S2/S3 default to HID. Put the unit into MIDI mode in Controller Editor "
        "before RETRACK will see the controls.",
    ),
    KnownDevice(
        "Traktor Kontrol X1 / F1", "Native Instruments", ("kontrol x1", "kontrol f1"), "midi", 2, False,
        "good", "generic_2deck", "Sends standard MIDI. LED feedback is supported.",
    ),
    KnownDevice(
        "Numark Mixtrack / Party Mix", "Numark", ("mixtrack", "party mix", "numark"), "midi+audio", 2, True,
        "good", "generic_2deck", "Class-compliant MIDI, no drivers needed.",
    ),
    KnownDevice(
        "Hercules DJControl", "Hercules", ("djcontrol", "hercules"), "midi+audio", 2, True,
        "good", "generic_2deck", "Class-compliant MIDI.",
    ),
    KnownDevice(
        "Denon DJ Prime / MC series", "Denon DJ / InMusic", ("denon", "prime 4", "mc7000", "mc4000"),
        "midi+audio", 4, True, "good", "generic_4deck", "Standard MIDI in controller mode.",
    ),
    KnownDevice(
        "Reloop", "Reloop", ("reloop",), "midi+audio", 2, True, "good", "generic_2deck", "",
    ),
    KnownDevice(
        "Akai APC / MPD", "Akai", ("apc", "mpd", "akai"), "midi", 0, False,
        "good", "generic_pads",
        "Not a DJ controller, but the pads map well to hot cues and to learn mode.",
    ),
    KnownDevice(
        "Novation Launchpad / Launchkey", "Novation", ("launchpad", "launchkey", "novation"),
        "midi", 0, False, "good", "generic_pads",
        "Grid maps to hot cues and to the learn-mode lanes. LED feedback supported.",
    ),
    KnownDevice(
        "Generic MIDI keyboard", "various", ("midi", "keyboard", "keystation", "mpk"), "midi", 0, False,
        "basic", "generic_pads", "Notes drive learn mode; knobs can be assigned by MIDI learn.",
    ),
)


def identify(port_name: str) -> KnownDevice | None:
    """Match a MIDI port name against the device database."""
    lowered = port_name.lower()
    for device in KNOWN_DEVICES:
        if any(pattern in lowered for pattern in device.port_patterns):
            return device
    return None


# ---------------------------------------------------------------------------
# Mapping
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Binding:
    """One control on the hardware bound to one action in RETRACK."""

    action: str
    #: "note" | "cc" | "pitchwheel"
    kind: str
    channel: int
    number: int
    #: Which deck this belongs to, or ``None`` for global controls.
    deck: int | None = None
    #: "toggle" | "trigger" | "absolute" | "relative"
    mode: str = "trigger"
    #: For relative encoders: how the value encodes direction.
    relative_style: str = "twos_complement"
    scale: float = 1.0
    invert: bool = False
    #: LED feedback: send this note/CC back to light the control.
    feedback: bool = False

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.kind, self.channel, self.number)

    def to_dict(self) -> dict:
        return {
            "action": self.action, "kind": self.kind, "channel": self.channel,
            "number": self.number, "deck": self.deck, "mode": self.mode,
            "relative_style": self.relative_style, "scale": self.scale,
            "invert": self.invert, "feedback": self.feedback,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Binding:
        return cls(
            action=data["action"], kind=data.get("kind", "cc"),
            channel=int(data.get("channel", 0)), number=int(data.get("number", 0)),
            deck=data.get("deck"), mode=data.get("mode", "trigger"),
            relative_style=data.get("relative_style", "twos_complement"),
            scale=float(data.get("scale", 1.0)), invert=bool(data.get("invert", False)),
            feedback=bool(data.get("feedback", False)),
        )


@dataclass(slots=True)
class ControllerMapping:
    name: str
    description: str = ""
    decks: int = 2
    bindings: list[Binding] = field(default_factory=list)
    _index: dict[tuple[str, int, int], Binding] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.reindex()

    def reindex(self) -> None:
        self._index = {b.key: b for b in self.bindings}

    def lookup(self, kind: str, channel: int, number: int) -> Binding | None:
        return self._index.get((kind, channel, number))

    def add(self, binding: Binding) -> None:
        self.bindings = [b for b in self.bindings if b.key != binding.key]
        self.bindings.append(binding)
        self.reindex()

    def to_dict(self) -> dict:
        return {
            "name": self.name, "description": self.description, "decks": self.decks,
            "bindings": [b.to_dict() for b in self.bindings],
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> ControllerMapping:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=data.get("name", "mapping"),
            description=data.get("description", ""),
            decks=int(data.get("decks", 2)),
            bindings=[Binding.from_dict(b) for b in data.get("bindings", [])],
        )


#: Actions the mapper can bind to. Names are stable API.
ACTIONS = {
    # transport
    "play_pause": "Play / pause the deck",
    "cue": "Cue (stop and return to the cue point)",
    "set_cue": "Set the cue point here",
    "sync": "Sync tempo and phase to the master deck",
    "nudge_forward": "Nudge forward",
    "nudge_back": "Nudge back",
    "jog": "Jog wheel (relative)",
    "pitch": "Pitch fader (absolute)",
    "keylock": "Toggle keylock",
    # loops
    "loop_1": "1-beat loop", "loop_2": "2-beat loop", "loop_4": "4-beat loop",
    "loop_8": "8-beat loop", "loop_exit": "Exit the loop",
    "loop_halve": "Halve the loop", "loop_double": "Double the loop",
    # cues
    "hotcue_1": "Hot cue 1", "hotcue_2": "Hot cue 2", "hotcue_3": "Hot cue 3",
    "hotcue_4": "Hot cue 4", "hotcue_5": "Hot cue 5", "hotcue_6": "Hot cue 6",
    "hotcue_7": "Hot cue 7", "hotcue_8": "Hot cue 8",
    # mixer
    "volume": "Channel fader", "eq_low": "EQ low", "eq_mid": "EQ mid",
    "eq_high": "EQ high", "filter": "Filter knob", "gain": "Channel trim",
    "cue_monitor": "Headphone cue", "crossfader": "Crossfader",
    "master_gain": "Master level", "cue_mix": "Headphone mix",
    # global
    "panic": "Stop everything", "record": "Toggle recording",
    "browse": "Browse the library (relative)", "load_deck": "Load the selected track",
    # learn mode
    "lane_1": "Learn lane 1", "lane_2": "Learn lane 2", "lane_3": "Learn lane 3",
    "lane_4": "Learn lane 4", "lane_5": "Learn lane 5",
}


def generic_mapping(decks: int = 2) -> ControllerMapping:
    """A sensible default that works with most class-compliant controllers.

    Follows the convention nearly every vendor uses: one MIDI channel per
    deck, transport on notes, continuous controls on the low CC numbers.
    """
    mapping = ControllerMapping(
        name=f"generic_{decks}deck",
        description=(
            f"Generic {decks}-deck layout. One MIDI channel per deck, transport on "
            "notes, faders and knobs on CC. Use MIDI learn to adapt it."
        ),
        decks=decks,
    )

    for deck in range(decks):
        channel = deck
        for number, action in (
            (0x0B, "play_pause"), (0x0C, "cue"), (0x58, "sync"), (0x0D, "keylock"),
            (0x10, "loop_1"), (0x11, "loop_2"), (0x12, "loop_4"), (0x13, "loop_8"),
            (0x14, "loop_exit"), (0x15, "loop_halve"), (0x16, "loop_double"),
        ):
            mapping.add(Binding(action, "note", channel, number, deck, "trigger", feedback=True))

        for index in range(8):
            mapping.add(
                Binding(f"hotcue_{index + 1}", "note", channel, 0x20 + index, deck,
                        "trigger", feedback=True)
            )

        for number, action in (
            (0x00, "pitch"), (0x07, "volume"), (0x0F, "eq_high"),
            (0x0B, "eq_mid"), (0x17, "eq_low"), (0x1A, "filter"), (0x04, "gain"),
        ):
            mapping.add(Binding(action, "cc", channel, number, deck, "absolute"))

        mapping.add(Binding("jog", "cc", channel, 0x21, deck, "relative"))

    # Global controls live on channel 15, which vendors rarely use for decks.
    mapping.add(Binding("crossfader", "cc", 15, 0x08, None, "absolute"))
    mapping.add(Binding("master_gain", "cc", 15, 0x09, None, "absolute"))
    mapping.add(Binding("cue_mix", "cc", 15, 0x0A, None, "absolute"))
    mapping.add(Binding("browse", "cc", 15, 0x64, None, "relative"))
    mapping.add(Binding("load_deck", "note", 15, 0x46, None, "trigger"))
    mapping.add(Binding("record", "note", 15, 0x48, None, "toggle", feedback=True))
    mapping.add(Binding("panic", "note", 15, 0x7F, None, "trigger"))

    for lane in range(5):
        mapping.add(Binding(f"lane_{lane + 1}", "note", 9, 0x24 + lane, None, "trigger"))

    return mapping


def builtin_mappings() -> dict[str, ControllerMapping]:
    """Mappings that ship with RETRACK, plus any the user has saved."""
    mappings = {
        "generic_2deck": generic_mapping(2),
        "generic_4deck": generic_mapping(4),
    }

    pads = ControllerMapping(
        name="generic_pads",
        description="Pad controller / keyboard: pads drive learn-mode lanes and hot cues.",
        decks=1,
    )
    for lane in range(8):
        pads.add(Binding(f"lane_{min(lane, 4) + 1}", "note", 9, 0x24 + lane, None, "trigger"))
        pads.add(Binding(f"hotcue_{lane + 1}", "note", 0, 0x30 + lane, 0, "trigger"))
    mappings["generic_pads"] = pads

    # Pioneer's DDJ family follows the generic convention closely enough that
    # the 4-deck default is a good starting point.
    mappings["pioneer_ddj_generic"] = generic_mapping(4)
    mappings["pioneer_ddj_generic"].name = "pioneer_ddj_generic"
    mappings["pioneer_cdj_generic"] = generic_mapping(1)
    mappings["pioneer_cdj_generic"].name = "pioneer_cdj_generic"

    # User mappings override the built-ins.
    try:
        from retrack.config import get_settings

        user_dir = get_settings().paths.data / "mappings"
        if user_dir.exists():
            for path in user_dir.glob("*.json"):
                try:
                    mapping = ControllerMapping.load(path)
                    mappings[mapping.name] = mapping
                except Exception as exc:
                    log.warning("could not load mapping %s: %s", path.name, exc)
    except Exception:
        pass

    return mappings


# ---------------------------------------------------------------------------
# Compatibility report
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CompatibilityReport:
    ports: list[dict] = field(default_factory=list)
    audio_devices: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    advice: list[str] = field(default_factory=list)

    @property
    def usable_controllers(self) -> list[dict]:
        return [p for p in self.ports if p.get("support") not in (None, "unsupported")]

    def to_dict(self) -> dict:
        return {
            "ports": self.ports,
            "audio_devices": self.audio_devices,
            "problems": self.problems,
            "advice": self.advice,
        }

    def summary_lines(self) -> list[str]:
        lines = ["DJ HARDWARE COMPATIBILITY", ""]
        if self.ports:
            lines.append("  MIDI inputs:")
            for port in self.ports:
                device = port.get("device") or "unrecognised device"
                support = port.get("support", "basic")
                lines.append(f"    [{support:>9}] {port['name']}")
                lines.append(f"                {device}")
                if port.get("notes"):
                    lines.append(f"                {port['notes']}")
                if port.get("mapping"):
                    lines.append(f"                mapping: {port['mapping']}")
        else:
            lines.append("  No MIDI inputs found.")
        lines.append("")

        if self.audio_devices:
            lines.append("  Audio outputs (best first):")
            for device in self.audio_devices[:6]:
                lines.append(
                    f"    {device['name'][:52]:<52} {device['api']:<12} "
                    f"{device['latency_ms']:>6.1f} ms"
                )
        else:
            lines.append("  No audio outputs enumerated.")

        if self.problems:
            lines.append("")
            lines.append("  Problems:")
            lines.extend(f"    ! {p}" for p in self.problems)
        if self.advice:
            lines.append("")
            lines.append("  Advice:")
            lines.extend(f"    - {a}" for a in self.advice)
        return lines


def check_compatibility() -> CompatibilityReport:
    """Probe attached hardware and report what RETRACK can do with it."""
    report = CompatibilityReport()

    if not deps.has("rtmidi"):
        report.problems.append(
            "python-rtmidi is not installed, so no controller can be used. "
            'Install with: pip install -e ".[live]"'
        )
    else:
        try:
            import mido

            for name in mido.get_input_names():
                device = identify(name)
                report.ports.append({
                    "name": name,
                    "device": device.name if device else None,
                    "vendor": device.vendor if device else None,
                    "support": device.support if device else "basic",
                    "decks": device.decks if device else 0,
                    "mapping": device.mapping if device else "generic_2deck",
                    "notes": device.notes if device else (
                        "Not in the device database. Generic MIDI mapping will be used; "
                        "use MIDI learn to assign controls."
                    ),
                })
        except Exception as exc:
            report.problems.append(f"could not enumerate MIDI ports: {exc}")

    if not deps.has("sounddevice"):
        report.problems.append(
            "sounddevice is not installed, so there is no audio output. "
            'Install with: pip install -e ".[live]"'
        )
    else:
        try:
            import sounddevice as sd

            apis = [api["name"] for api in sd.query_hostapis()]
            devices = []
            for index, device in enumerate(sd.query_devices()):
                if device["max_output_channels"] < 2:
                    continue
                api = apis[device["hostapi"]] if device["hostapi"] < len(apis) else "?"
                devices.append({
                    "index": index,
                    "name": str(device["name"]),
                    "api": api,
                    "channels": int(device["max_output_channels"]),
                    "latency_ms": round(float(device["default_low_output_latency"]) * 1000, 2),
                })
            # ASIO and WASAPI-exclusive give the lowest latency on Windows.
            priority = {"ASIO": 0, "Windows WASAPI": 1, "Windows DirectSound": 2, "MME": 3}
            devices.sort(key=lambda d: (priority.get(d["api"], 9), d["latency_ms"]))
            report.audio_devices = devices
        except Exception as exc:
            report.problems.append(f"could not enumerate audio devices: {exc}")

    # ---- advice -----------------------------------------------------------
    apis_present = {d["api"] for d in report.audio_devices}
    if report.audio_devices:
        best = report.audio_devices[0]
        if "ASIO" not in apis_present:
            report.advice.append(
                "No ASIO driver found. WASAPI works, but installing ASIO4ALL or your "
                "interface's own ASIO driver typically halves the latency."
            )
        if best["latency_ms"] > 20:
            report.advice.append(
                f"The best available output reports {best['latency_ms']:.0f} ms of "
                "latency, which is too high to beatmatch by ear. Lower the block size "
                "in the audio settings or switch to an ASIO device."
            )
        multi = [d for d in report.audio_devices if d["channels"] >= 4]
        if multi:
            report.advice.append(
                f"'{multi[0]['name']}' has {multi[0]['channels']} outputs — enough for "
                "master plus a separate headphone cue."
            )
        else:
            report.advice.append(
                "No 4-output device found. Cue monitoring needs either a controller "
                "with a built-in soundcard or a second interface."
            )

    if any(p["support"] == "partial" for p in report.ports):
        report.advice.append(
            "One or more controllers are only partially supported over generic MIDI. "
            "Check that the unit is in MIDI mode rather than HID mode."
        )
    if not report.ports and deps.has("rtmidi"):
        report.advice.append(
            "No controller detected. RETRACK is fully playable from the keyboard and "
            "mouse; plug a controller in and it will be picked up on the next scan."
        )
    return report
