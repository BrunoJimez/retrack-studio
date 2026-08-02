"""The originality verdict.

This module produces the number the user asked for — "how much of this track
is original and how much comes from somewhere else" — and it is the part of
the program where being careless would do real harm. A confident-sounding
"73% original" that is actually meaningless could cost someone a release or a
false accusation.

So the design rules here are strict:

* **Scoped, never absolute.** The score is always relative to the reference
  library that was searched. Ten tracks in the library means the score answers
  a question about those ten tracks and nothing else.
* **Dimensions stay separate.** Melodic, harmonic, rhythmic and timbral
  similarity carry completely different weight — legally and creatively — and
  are reported individually with that context attached.
* **The verdict is evidence, not a conclusion.** Every finding names what was
  measured, where, and how confident the measurement is, so a human can check
  it. The report states in plain language that it is not a legal determination.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from retrack.analysis.features import TrackAnalysis
from retrack.authorship.fingerprint import Fingerprint, FingerprintMatch
from retrack.authorship.similarity import SimilarityBreakdown
from retrack.logging_setup import get_logger

log = get_logger(__name__)


#: How much each dimension counts toward the "derived material" figure, and
#: why. These are judgement calls informed by how copyright disputes actually
#: turn out, not measurements, and the report prints them so the user can
#: disagree.
DIMENSION_CONTEXT = {
    "melodic": (
        "Melody is what copyright disputes are actually decided on. A high score "
        "here is the one that matters."
    ),
    "harmonic": (
        "Chord progressions are almost never protectable by themselves — the same "
        "four chords underpin thousands of released tracks."
    ),
    "rhythmic": (
        "Drum patterns are functional. Four-on-the-floor, a backbeat, an amen-style "
        "break: these are genre vocabulary, not authorship."
    ),
    "timbral": (
        "Timbre similarity reflects sound-design and production choices. It signals "
        "shared references or shared presets far more often than copying."
    ),
    "structural": (
        "Arrangement conventions — 8-bar phrases, intro/build/drop — are shared by "
        "an entire genre and carry essentially no authorship weight."
    ),
    "acoustic": (
        "Acoustic fingerprint agreement means the *same recording* is present. This "
        "is the only dimension that indicates literal reuse of audio."
    ),
}


@dataclass(slots=True)
class Finding:
    """One piece of evidence linking the query to a reference."""

    reference_name: str
    reference_path: str
    kind: str  # acoustic | melodic | harmonic | rhythmic | timbral | structural
    score: float
    confidence: float
    description: str
    #: Where in the query this applies, in seconds.
    query_start: float = 0.0
    query_end: float = 0.0
    evidence: list[str] = field(default_factory=list)

    @property
    def severity(self) -> str:
        if self.kind == "acoustic" and self.score > 0.55:
            return "critical"
        if self.kind == "melodic" and self.score > 0.55:
            return "high"
        if self.score > 0.75:
            return "medium"
        if self.score > 0.5:
            return "low"
        return "informational"

    def to_dict(self) -> dict:
        return {
            "reference_name": self.reference_name,
            "reference_path": self.reference_path,
            "kind": self.kind,
            "score": round(self.score, 4),
            "confidence": round(self.confidence, 4),
            "severity": self.severity,
            "description": self.description,
            "query_start": round(self.query_start, 2),
            "query_end": round(self.query_end, 2),
            "evidence": list(self.evidence),
        }


@dataclass(slots=True)
class OriginalityReport:
    track_name: str
    #: Number of references actually compared against.
    library_size: int
    findings: list[Finding] = field(default_factory=list)
    #: Best similarity seen per dimension, across the whole library.
    dimension_peaks: dict[str, float] = field(default_factory=dict)
    #: Fraction of the track's duration covered by an acoustic match.
    matched_duration_s: float = 0.0
    duration_s: float = 0.0
    #: Self-similarity: how much of the track is internally repeated.
    internal_repetition: float = 0.0

    @property
    def acoustic_coverage(self) -> float:
        return float(np.clip(self.matched_duration_s / max(self.duration_s, 1e-6), 0.0, 1.0))

    @property
    def derived_score(self) -> float:
        """0-1: how much of this track is accounted for by the library.

        Weighted so acoustic reuse and melodic overlap dominate. Harmonic,
        rhythmic and structural similarity contribute very little on purpose —
        they are genre convention far more often than they are derivation.
        """
        peaks = self.dimension_peaks
        return float(
            np.clip(
                0.50 * peaks.get("acoustic", 0.0)
                + 0.28 * peaks.get("melodic", 0.0)
                + 0.09 * peaks.get("timbral", 0.0)
                + 0.07 * peaks.get("harmonic", 0.0)
                + 0.04 * peaks.get("rhythmic", 0.0)
                + 0.02 * peaks.get("structural", 0.0),
                0.0,
                1.0,
            )
        )

    @property
    def originality_score(self) -> float:
        return 1.0 - self.derived_score

    @property
    def verdict(self) -> str:
        if self.library_size == 0:
            return "not assessed"
        acoustic = self.dimension_peaks.get("acoustic", 0.0)
        melodic = self.dimension_peaks.get("melodic", 0.0)
        if acoustic > 0.55:
            return "contains material from the reference library"
        if acoustic > 0.25:
            return "partial acoustic match found"
        if melodic > 0.6:
            return "strong melodic resemblance"
        if melodic > 0.35:
            return "moderate melodic resemblance"
        if self.derived_score > 0.35:
            return "shares genre conventions"
        return "no significant overlap found"

    @property
    def critical_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity in ("critical", "high")]

    def statistics(self) -> dict[str, Any]:
        """The headline numbers, with their caveats attached."""
        return {
            "originality_pct": round(self.originality_score * 100, 1),
            "derived_pct": round(self.derived_score * 100, 1),
            "acoustic_coverage_pct": round(self.acoustic_coverage * 100, 1),
            "matched_seconds": round(self.matched_duration_s, 1),
            "duration_seconds": round(self.duration_s, 1),
            "internal_repetition_pct": round(self.internal_repetition * 100, 1),
            "library_size": self.library_size,
            "findings": len(self.findings),
            "critical_findings": len(self.critical_findings),
            "verdict": self.verdict,
            "dimension_peaks": {k: round(v, 4) for k, v in self.dimension_peaks.items()},
            "scope_note": (
                f"These figures describe this track relative to the {self.library_size} "
                "reference track(s) that were searched. They are not a statement about "
                "all recorded music, and they are not a legal determination."
            ),
        }

    def to_dict(self) -> dict:
        return {
            "track_name": self.track_name,
            "statistics": self.statistics(),
            "dimension_context": DIMENSION_CONTEXT,
            "findings": [f.to_dict() for f in self.findings],
        }

    def summary_lines(self) -> list[str]:
        stats = self.statistics()
        lines = [
            f"AUTHORSHIP / ORIGINALITY — {self.track_name}",
            "",
            f"  Verdict            {self.verdict}",
            f"  Originality        {stats['originality_pct']:.1f}%  "
            f"(derived {stats['derived_pct']:.1f}%)",
            f"  Acoustic coverage  {stats['acoustic_coverage_pct']:.1f}% of the track "
            f"({stats['matched_seconds']:.0f}s of {stats['duration_seconds']:.0f}s)",
            f"  Internal repeats   {stats['internal_repetition_pct']:.1f}%",
            f"  Library searched   {self.library_size} track(s)",
            "",
        ]
        if self.dimension_peaks:
            lines.append("  Peak similarity by dimension:")
            for name, value in sorted(
                self.dimension_peaks.items(), key=lambda kv: -kv[1]
            ):
                bar = "#" * int(value * 28)
                lines.append(f"    {name:<12} {value * 100:5.1f}%  {bar}")
            lines.append("")
        if self.findings:
            lines.append("  Findings:")
            for finding in self.findings[:12]:
                lines.append(
                    f"    [{finding.severity:>13}] {finding.kind:<11} "
                    f"{finding.score * 100:5.1f}%  {finding.reference_name}"
                )
                lines.append(f"                    {finding.description}")
        else:
            lines.append("  No findings.")
        lines.append("")
        lines.append(f"  {stats['scope_note']}")
        return lines


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def build_report(
    analysis: TrackAnalysis,
    *,
    fingerprint: Fingerprint | None = None,
    comparisons: list[tuple[str, str, SimilarityBreakdown, list[FingerprintMatch]]] | None = None,
    internal_repetition: float = 0.0,
) -> OriginalityReport:
    """Assemble the report from per-reference comparison results.

    *comparisons* is ``[(name, path, breakdown, acoustic_matches), ...]``.
    """
    comparisons = comparisons or []
    report = OriginalityReport(
        track_name=analysis.display_name,
        library_size=len(comparisons),
        duration_s=analysis.duration,
        internal_repetition=internal_repetition,
    )

    peaks: dict[str, float] = {}
    matched_ranges: list[tuple[float, float]] = []

    for name, path, breakdown, matches in comparisons:
        # ---- acoustic ------------------------------------------------------
        for match in matches:
            score = float(np.clip(match.confidence, 0.0, 1.0))
            peaks["acoustic"] = max(peaks.get("acoustic", 0.0), score)
            matched_ranges.append((match.query_start, match.query_end))
            report.findings.append(
                Finding(
                    reference_name=name,
                    reference_path=path,
                    kind="acoustic",
                    score=score,
                    confidence=match.confidence,
                    description=(
                        f"{match.aligned_hashes} fingerprint landmarks align at a constant "
                        f"offset of {match.offset_s:+.2f}s across "
                        f"{match.query_end - match.query_start:.1f}s of this track. "
                        "Consistent alignment at one offset indicates the same recording, "
                        "not coincidental similarity."
                    ),
                    query_start=match.query_start,
                    query_end=match.query_end,
                    evidence=[
                        f"aligned hashes: {match.aligned_hashes}",
                        f"query coverage: {match.coverage:.1%}",
                        f"time offset: {match.offset_s:+.3f}s",
                    ],
                )
            )

        # ---- musical dimensions --------------------------------------------
        for kind, value in (
            ("melodic", breakdown.melodic),
            ("harmonic", breakdown.harmonic),
            ("rhythmic", breakdown.rhythmic),
            ("timbral", breakdown.timbral),
            ("structural", breakdown.structural),
        ):
            peaks[kind] = max(peaks.get(kind, 0.0), value)
            # Only report what is above the level two unrelated tracks in the
            # same genre would reach anyway.
            threshold = {
                "melodic": 0.28, "harmonic": 0.55, "rhythmic": 0.62,
                "timbral": 0.80, "structural": 0.70,
            }[kind]
            if value < threshold:
                continue
            report.findings.append(
                Finding(
                    reference_name=name,
                    reference_path=path,
                    kind=kind,
                    score=value,
                    confidence=0.6 if kind == "melodic" else 0.45,
                    description=f"{kind} similarity {value:.1%}. {DIMENSION_CONTEXT[kind]}",
                    evidence=breakdown.details.get(kind, []),
                )
            )

    report.dimension_peaks = peaks

    # Union of matched ranges, so overlapping matches are not double counted.
    if matched_ranges:
        matched_ranges.sort()
        merged: list[list[float]] = [list(matched_ranges[0])]
        for start, end in matched_ranges[1:]:
            if start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        report.matched_duration_s = sum(b - a for a, b in merged)

    # Severity first, then score.
    order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "informational": 4}
    report.findings.sort(key=lambda f: (order[f.severity], -f.score))

    log.info(
        "originality: %s — %.1f%% original vs %d references (%d findings)",
        report.track_name, report.originality_score * 100, report.library_size,
        len(report.findings),
    )
    return report
