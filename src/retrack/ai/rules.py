"""The deterministic expert system.

Every number, every judgement and every piece of advice RETRACK gives comes
from here. The optional local LLM never computes anything — it only rewrites
these findings into flowing prose. That separation is deliberate: a language
model asked to reason about a mix will invent plausible-sounding numbers, and
a tool that quietly hallucinates "your kick is at 62 Hz" is worse than one
that says nothing.

Each rule is a small function that looks at the analysis and returns zero or
more :class:`Insight` objects. Adding knowledge to RETRACK means adding a
rule here, which keeps the expertise inspectable and testable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from retrack.analysis.features import TrackAnalysis
from retrack.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class Insight:
    """One observation, with its evidence and what to do about it."""

    category: str  # rhythm | harmony | arrangement | sound | mix | performance | learning
    title: str
    observation: str
    #: Why it matters, in production terms.
    why: str = ""
    #: Concrete action, when there is one.
    action: str = ""
    severity: str = "info"  # info | tip | warning | problem
    confidence: float = 0.7
    #: The measured values behind it, so nothing is unfalsifiable.
    evidence: dict[str, float | str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "title": self.title,
            "observation": self.observation,
            "why": self.why,
            "action": self.action,
            "severity": self.severity,
            "confidence": round(self.confidence, 3),
            "evidence": dict(self.evidence),
        }


RuleFunction = Callable[[TrackAnalysis], list[Insight]]
_RULES: list[tuple[str, RuleFunction]] = []


def rule(name: str):
    """Register a rule function."""

    def decorator(function: RuleFunction) -> RuleFunction:
        _RULES.append((name, function))
        return function

    return decorator


# ---------------------------------------------------------------------------
# Rhythm
# ---------------------------------------------------------------------------


@rule("tempo_context")
def _tempo_context(analysis: TrackAnalysis) -> list[Insight]:
    if not analysis.rhythm:
        return []
    bpm = analysis.rhythm.bpm.value
    out: list[Insight] = []

    ranges = [
        (60, 90, "downtempo / hip hop"),
        (90, 110, "hip hop / breaks / slow house"),
        (110, 120, "deep house / disco"),
        (120, 128, "house / tech house"),
        (128, 135, "techno / progressive"),
        (135, 145, "trance / hard techno / dubstep (half-time)"),
        (145, 165, "hard dance / footwork"),
        (165, 180, "drum & bass / jungle"),
        (180, 220, "hardcore / gabber"),
    ]
    genre_range = next((label for low, high, label in ranges if low <= bpm < high), "unusual")

    out.append(
        Insight(
            category="rhythm",
            title=f"{bpm:.1f} BPM — {genre_range}",
            observation=(
                f"The track runs at {bpm:.2f} BPM, which puts it in {genre_range} territory."
            ),
            why=(
                "Tempo determines what you can mix this with. Most DJ software will "
                "stretch about ±6% before it sounds obviously processed, so this track "
                f"sits comfortably alongside anything from {bpm * 0.94:.0f} to "
                f"{bpm * 1.06:.0f} BPM."
            ),
            confidence=analysis.rhythm.bpm.confidence,
            evidence={"bpm": round(bpm, 2), "method": analysis.rhythm.bpm.method},
        )
    )
    return out


@rule("grid_quantisation")
def _grid_quantisation(analysis: TrackAnalysis) -> list[Insight]:
    rhythm = analysis.rhythm
    if not rhythm:
        return []

    deviation = rhythm.groove_deviation_ms
    if deviation < 6:
        observation = (
            f"Onsets sit {deviation:.1f} ms from the grid on average — this was "
            "programmed with quantise on and never nudged."
        )
        why = (
            "Rigid quantisation is a stylistic choice, not a mistake. It is what makes "
            "techno feel mechanical and relentless. It is also what makes the track "
            "trivially easy to beatmatch."
        )
        action = ""
    elif deviation < 18:
        observation = (
            f"Onsets deviate {deviation:.1f} ms from the grid — lightly humanised, or "
            "quantised with a strength below 100%."
        )
        why = (
            "This is the sweet spot most producers aim for: tight enough to feel "
            "locked, loose enough to breathe."
        )
        action = "Try quantise strength around 85-90% if you want the same feel."
    else:
        observation = (
            f"Onsets deviate {deviation:.1f} ms from the grid — this was played in, "
            "or heavily humanised."
        )
        why = (
            "Above roughly 20 ms the looseness is audible as groove rather than as "
            "error. It also means the beat grid is an approximation, and DJ software "
            "may struggle to lock onto it."
        )
        action = "If you are rebuilding this, play the parts in rather than drawing them."

    return [
        Insight(
            category="rhythm",
            title="Timing feel",
            observation=observation,
            why=why,
            action=action,
            confidence=0.7,
            evidence={"grid_deviation_ms": round(deviation, 2)},
        )
    ]


@rule("swing")
def _swing(analysis: TrackAnalysis) -> list[Insight]:
    rhythm = analysis.rhythm
    if not rhythm or rhythm.swing_ratio <= 0.52 or rhythm.swing_confidence < 0.3:
        return []
    percent = (rhythm.swing_ratio - 0.5) * 200
    return [
        Insight(
            category="rhythm",
            title=f"Swung, roughly {percent:.0f}%",
            observation=(
                f"Off-beat eighths land at {rhythm.swing_ratio:.3f} of the beat rather "
                f"than 0.5 — about {percent:.0f}% swing."
            ),
            why=(
                "Swing is the single biggest lever on how a groove feels. At this "
                "setting the track shuffles rather than marching, which is characteristic "
                "of house and UK garage."
            ),
            action=(
                f"Set your sequencer's swing to about {percent:.0f}% before programming "
                "anything, or the new parts will fight the existing groove."
            ),
            confidence=rhythm.swing_confidence,
            evidence={"swing_ratio": round(rhythm.swing_ratio, 3)},
        )
    ]


# ---------------------------------------------------------------------------
# Harmony
# ---------------------------------------------------------------------------


@rule("harmonic_mixing")
def _harmonic_mixing(analysis: TrackAnalysis) -> list[Insight]:
    tonal = analysis.tonal
    if not tonal:
        return []
    compatible = tonal.compatible_camelot()
    return [
        Insight(
            category="harmony",
            title=f"{tonal.key_name} — Camelot {tonal.camelot}",
            observation=(
                f"The track is in {tonal.key_name} ({tonal.mode_name}), Camelot "
                f"{tonal.camelot}, Open Key {tonal.open_key}."
            ),
            why=(
                "For harmonic mixing, this blends with "
                f"{', '.join(compatible[1:])} — one step either way around the wheel, "
                "plus the relative major/minor. Mixing outside those clashes."
            ),
            action=(
                f"Tag this as {tonal.camelot} in your library so it sorts with its "
                "compatible neighbours."
            ),
            confidence=tonal.key.confidence,
            evidence={
                "key": tonal.key_name,
                "camelot": tonal.camelot,
                "scale_conformity": round(tonal.scale_conformity, 3),
            },
        )
    ]


@rule("progression")
def _progression(analysis: TrackAnalysis) -> list[Insight]:
    tonal = analysis.tonal
    if not tonal or len(tonal.chords) < 2:
        return []
    numerals = tonal.roman_numerals()[:8]
    labels = tonal.chord_progression_labels(8)
    if not numerals:
        return []

    famous = {
        ("i", "VI", "III", "VII"): "the 'Andalusian'-adjacent minor loop used across EDM",
        ("i", "iv", "v"): "a plain minor cadence",
        ("I", "V", "vi", "IV"): "the four-chord pop progression",
        ("vi", "IV", "I", "V"): "the pop-punk / anthem progression",
        ("i", "VII", "VI", "VII"): "a classic trance progression",
    }
    key = tuple(numerals[:4])
    known = famous.get(key)

    return [
        Insight(
            category="harmony",
            title="Chord progression",
            observation=f"{' - '.join(labels[:4])}  ({' - '.join(numerals[:4])})",
            why=(
                (f"This is {known}. " if known else "")
                + "Written as numerals rather than chord names, the progression "
                "transposes to any key without rethinking it."
            ),
            action="Practise the numerals; that is what makes it reusable.",
            confidence=float(np.mean([c.confidence for c in tonal.chords[:8]])),
            evidence={"progression": " - ".join(labels[:8])},
        )
    ]


@rule("tuning")
def _tuning(analysis: TrackAnalysis) -> list[Insight]:
    tonal = analysis.tonal
    if not tonal or abs(tonal.tuning_cents_offset) < 12:
        return []
    return [
        Insight(
            category="harmony",
            title="Non-standard tuning",
            observation=(
                f"Reference pitch is about {tonal.tuning_hz:.1f} Hz — "
                f"{tonal.tuning_cents_offset:+.0f} cents from A440."
            ),
            why=(
                "Either this was deliberately tuned away from A440, or it has been "
                "pitched — a sped-up rip, or a DJ edit bounced with the pitch fader up. "
                "Layering anything at A440 on top will beat against it."
            ),
            action=(
                f"Tune your instruments to {tonal.tuning_hz:.1f} Hz before adding parts."
            ),
            severity="warning",
            confidence=0.7,
            evidence={"tuning_hz": round(tonal.tuning_hz, 2)},
        )
    ]


# ---------------------------------------------------------------------------
# Arrangement
# ---------------------------------------------------------------------------


@rule("phrasing")
def _phrasing(analysis: TrackAnalysis) -> list[Insight]:
    structure = analysis.structure
    if not structure or not structure.segments:
        return []

    lengths = [s.bar_length for s in structure.segments if s.bar_length > 0]
    if not lengths:
        return []
    irregular = [n for n in lengths if n % 4 != 0]
    out = [
        Insight(
            category="arrangement",
            title=f"{len(structure.segments)} sections",
            observation=structure.form,
            why=(
                "Section lengths drive mixability. DJs count in 8- and 16-bar phrases, "
                "and a track whose sections line up with that is far easier to blend."
            ),
            confidence=0.65,
            evidence={"form": structure.form, "sections": len(structure.segments)},
        )
    ]
    if irregular:
        out.append(
            Insight(
                category="arrangement",
                title="Irregular phrase lengths",
                observation=(
                    f"{len(irregular)} section(s) are not a multiple of 4 bars: "
                    f"{irregular}."
                ),
                why=(
                    "Odd section lengths make the track hard to mix — the incoming "
                    "track's phrases will drift out of alignment."
                ),
                action=(
                    "If this is your own track, consider padding those sections to the "
                    "nearest 4 or 8 bars."
                ),
                severity="tip",
                confidence=0.5,
                evidence={"irregular_lengths": str(irregular)},
            )
        )
    return out


@rule("mix_points")
def _mix_points(analysis: TrackAnalysis) -> list[Insight]:
    structure = analysis.structure
    if not structure or not structure.mix_in_points:
        return []

    def timecode(seconds: float) -> str:
        return f"{int(seconds // 60)}:{seconds % 60:04.1f}"

    return [
        Insight(
            category="performance",
            title="Where to mix",
            observation=(
                "Mix in at " + ", ".join(timecode(t) for t in structure.mix_in_points[:3])
                + "; mix out at "
                + ", ".join(timecode(t) for t in structure.mix_out_points[:3])
                + (
                    f". Main drop at {timecode(structure.main_drop_time)}."
                    if structure.main_drop_time
                    else "."
                )
            ),
            why=(
                "These are sections with a steady beat and no dominant melodic hook, so "
                "they blend without two melodies clashing."
            ),
            action="These are exported as hot cues in the rekordbox/Serato files.",
            confidence=0.55,
            evidence={"mix_in_count": len(structure.mix_in_points)},
        )
    ]


# ---------------------------------------------------------------------------
# Mix and mastering
# ---------------------------------------------------------------------------


@rule("loudness")
def _loudness(analysis: TrackAnalysis) -> list[Insight]:
    if not analysis.mix or not analysis.mix.loudness:
        return []
    loudness = analysis.mix.loudness
    integrated = loudness.get("integrated_lufs")
    if integrated is None:
        return []

    out = [
        Insight(
            category="mix",
            title=f"Mastered to {integrated:.1f} LUFS — {loudness.get('verdict', '')}",
            observation=loudness.get("verdict_explanation", ""),
            why=(
                "Streaming platforms normalise to about -14 LUFS. Anything louder is "
                "turned down on playback, so extra limiting past that point costs "
                "dynamics without gaining volume. Club playback does not normalise, "
                "which is why club masters are louder."
            ),
            action=(
                "Match this level if you are producing for the same context."
                if integrated > -12
                else "This has headroom for a louder master if you need it."
            ),
            confidence=0.9,
            evidence={
                "integrated_lufs": integrated,
                "loudness_range_lu": loudness.get("loudness_range_lu", 0),
                "true_peak_dbtp": loudness.get("true_peak_dbtp", 0),
            },
        )
    ]

    true_peak = loudness.get("true_peak_dbtp", -1.0)
    if true_peak > -0.1:
        out.append(
            Insight(
                category="mix",
                title="True peak above 0 dBTP",
                observation=f"True peak reaches {true_peak:+.2f} dBTP.",
                why=(
                    "Inter-sample peaks above 0 dBTP clip when the file is encoded to "
                    "MP3 or AAC, even though the samples themselves never exceed full "
                    "scale. The distortion appears only after encoding, which is why it "
                    "is so often missed."
                ),
                action="Set your limiter ceiling to -1.0 dBTP.",
                severity="problem",
                confidence=0.9,
                evidence={"true_peak_dbtp": true_peak},
            )
        )
    return out


@rule("stereo")
def _stereo(analysis: TrackAnalysis) -> list[Insight]:
    mix = analysis.mix
    if not mix:
        return []
    out: list[Insight] = []

    if mix.phase_correlation < 0.15:
        out.append(
            Insight(
                category="mix",
                title="Phase correlation is low",
                observation=f"L/R correlation is {mix.phase_correlation:.2f}.",
                why=(
                    "Below about 0.2, significant content cancels when the signal is "
                    "summed to mono — which is what happens on a club's sub, on a phone "
                    "speaker, and on many PA systems."
                ),
                action="Check the mix in mono and narrow whatever disappears.",
                severity="problem",
                confidence=0.85,
                evidence={"phase_correlation": round(mix.phase_correlation, 3)},
            )
        )

    if mix.width_per_band:
        low = mix.width_per_band.get("sub", 0.0) + mix.width_per_band.get("bass", 0.0)
        if low > 0.35:
            out.append(
                Insight(
                    category="mix",
                    title="Wide low end",
                    observation=f"The sub and bass bands have a width figure of {low:.2f}.",
                    why=(
                        "Stereo information below ~120 Hz is not localisable by ear, but "
                        "it does cause phase cancellation and it wastes headroom on a "
                        "large system."
                    ),
                    action="Sum everything below 120 Hz to mono.",
                    severity="tip",
                    confidence=0.7,
                    evidence={"low_band_width": round(low, 3)},
                )
            )
    return out


@rule("sidechain")
def _sidechain(analysis: TrackAnalysis) -> list[Insight]:
    if not analysis.mix or not analysis.mix.sidechain:
        return []
    link = max(analysis.mix.sidechain, key=lambda s: s.get("depth_db", 0))
    return [
        Insight(
            category="mix",
            title="Sidechain compression detected",
            observation=(
                f"The {link['target']} ducks by about {link['depth_db']:.0f} dB after "
                f"every {link['source']}, recovering over {link['release_ms']:.0f} ms."
            ),
            why=(
                "This does two jobs at once: it clears space so the kick and bass stop "
                "fighting for the same frequencies, and the rhythmic gain movement "
                "becomes part of the groove."
            ),
            action=(
                f"Compressor on the {link['target']}, keyed from the {link['source']}, "
                f"release around {link['release_ms']:.0f} ms. The release is the "
                "parameter that sets how the pump feels."
            ),
            confidence=link.get("confidence", 0.6),
            evidence={
                "depth_db": link.get("depth_db", 0),
                "release_ms": link.get("release_ms", 0),
            },
        )
    ]


@rule("codec")
def _codec(analysis: TrackAnalysis) -> list[Insight]:
    mix = analysis.mix
    if not mix or not mix.codec_guess or not mix.lossy_cutoff_hz:
        return []
    return [
        Insight(
            category="mix",
            title="Source appears to be lossy",
            observation=(
                f"The spectrum stops abruptly at {mix.lossy_cutoff_hz / 1000:.1f} kHz — "
                f"consistent with {mix.codec_guess}."
            ),
            why=(
                "You are analysing a compressed copy, not a master. Everything above "
                "the cutoff is gone, so any conclusion about the top end — air, cymbal "
                "detail, harshness — is about the encode rather than the mix. Stems "
                "separated from it inherit the same ceiling."
            ),
            action="Re-run on a WAV or FLAC source if you have one.",
            severity="warning",
            confidence=0.75,
            evidence={"cutoff_hz": mix.lossy_cutoff_hz, "codec": mix.codec_guess},
        )
    ]


# ---------------------------------------------------------------------------
# Sound design
# ---------------------------------------------------------------------------


@rule("sound_design")
def _sound_design(analysis: TrackAnalysis) -> list[Insight]:
    out: list[Insight] = []
    for guess in analysis.sound_design:
        out.append(
            Insight(
                category="sound",
                title=f"{guess.stem}: {guess.synthesis_type}",
                observation=(
                    f"Filter {guess.filter_type} around {guess.filter_cutoff_hz:.0f} Hz"
                    + (" with a moving cutoff" if guess.filter_envelope else "")
                    + f"; {guess.unison_voices} voice(s)"
                    + (f" detuned {guess.detune_cents:.0f} cents" if guess.detune_cents > 3 else "")
                    + f"; envelope A {guess.attack * 1000:.0f} ms, "
                    f"D {guess.decay * 1000:.0f} ms, S {guess.sustain:.2f}, "
                    f"R {guess.release * 1000:.0f} ms."
                ),
                why=(
                    "These are the settings that reproduce what is heard. Many different "
                    "patches can produce the same spectrum, so treat this as a starting "
                    "point that gets you close, not as the original patch."
                ),
                action=guess.recipe,
                severity="tip",
                confidence=guess.confidence,
                evidence={"synthesis": guess.synthesis_type, "stem": guess.stem},
            )
        )
    return out


# ---------------------------------------------------------------------------
# Learning
# ---------------------------------------------------------------------------


@rule("difficulty")
def _difficulty(analysis: TrackAnalysis) -> list[Insight]:
    """Estimate how hard this track is to reproduce, and what to learn first."""
    factors: list[tuple[str, float]] = []

    if analysis.rhythm:
        factors.append(
            ("timing", min(1.0, analysis.rhythm.groove_deviation_ms / 25.0))
        )
        if analysis.rhythm.swing_ratio > 0.55:
            factors.append(("swing", 0.6))
        if not analysis.rhythm.is_constant_tempo:
            factors.append(("tempo changes", 0.8))
    if analysis.tonal:
        qualities = {c.quality for c in analysis.tonal.chords}
        extended = {q for q in qualities if any(x in q for x in ("7", "9", "sus", "dim", "aug"))}
        factors.append(("harmony", min(1.0, len(extended) / 4.0)))
    if analysis.drums:
        factors.append(("drum complexity", min(1.0, len(analysis.drums.patterns) / 7.0)))
    if analysis.parts:
        polyphony = max((p.polyphony for p in analysis.parts.values()), default=1.0)
        factors.append(("polyphony", min(1.0, (polyphony - 1.0) / 3.0)))
    if analysis.structure:
        factors.append(("arrangement", min(1.0, len(analysis.structure.segments) / 12.0)))

    if not factors:
        return []

    score = float(np.mean([v for _, v in factors]))
    level = (
        "beginner-friendly" if score < 0.3
        else "intermediate" if score < 0.55
        else "advanced" if score < 0.75
        else "expert"
    )
    hardest = max(factors, key=lambda item: item[1])

    return [
        Insight(
            category="learning",
            title=f"Difficulty: {level}",
            observation=(
                f"Overall complexity scores {score:.2f} out of 1. The hardest part to "
                f"reproduce is the {hardest[0]}."
            ),
            why=(
                "This is a rough guide to what to expect, based on timing looseness, "
                "harmonic vocabulary, how many drum voices are in play and how dense "
                "the parts are."
            ),
            action=f"Start with the drums, then the bass; leave the {hardest[0]} for last.",
            confidence=0.5,
            evidence={name: round(value, 3) for name, value in factors},
        )
    ]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def evaluate(analysis: TrackAnalysis) -> list[Insight]:
    """Run every rule. A failing rule never stops the others."""
    insights: list[Insight] = []
    for name, function in _RULES:
        try:
            insights.extend(function(analysis))
        except Exception as exc:
            log.warning("rule '%s' failed: %s", name, exc)

    severity_order = {"problem": 0, "warning": 1, "tip": 2, "info": 3}
    insights.sort(key=lambda i: (severity_order.get(i.severity, 4), -i.confidence))
    log.info("rule engine produced %d insights from %d rules", len(insights), len(_RULES))
    return insights


def rule_names() -> list[str]:
    return [name for name, _ in _RULES]
