"""Authorship, plagiarism screening and originality statistics.

Read ``docs/LEGAL.md`` before relying on any of this. RETRACK measures
similarity; it does not — and cannot — determine infringement.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from retrack.analysis.features import TrackAnalysis
from retrack.authorship.database import ReferenceDatabase, ReferenceTrack
from retrack.authorship.fingerprint import (
    Fingerprint,
    FingerprintMatch,
    build_fingerprint,
    match_fingerprints,
    self_similarity_regions,
)
from retrack.authorship.originality import Finding, OriginalityReport, build_report
from retrack.authorship.similarity import SimilarityBreakdown, compare
from retrack.logging_setup import get_logger

log = get_logger(__name__)

__all__ = [
    "Finding",
    "Fingerprint",
    "FingerprintMatch",
    "OriginalityReport",
    "ReferenceDatabase",
    "ReferenceTrack",
    "SimilarityBreakdown",
    "build_fingerprint",
    "build_report",
    "compare",
    "match_fingerprints",
    "screen_track",
    "self_similarity_regions",
]


def screen_track(
    analysis: TrackAnalysis,
    database: ReferenceDatabase,
    *,
    audio: np.ndarray | None = None,
    sr: int = 44100,
    max_candidates: int = 12,
    load_reference_analyses: bool = True,
    progress=None,
) -> OriginalityReport:
    """Screen *analysis* against the reference library.

    The two stages are deliberately different in cost. The fingerprint index
    narrows thousands of references down to a handful in one indexed query;
    only those few get the expensive musical comparison, which needs the
    reference's own full analysis.
    """
    if audio is None:
        from retrack.audio.io import load_audio

        buffer = load_audio(analysis.source_path, sr=11025, mono=True, max_duration=900)
        audio, sr = buffer.mono(), buffer.sr

    fingerprint = build_fingerprint(audio, sr, source=analysis.source_path)

    # Internal repetition — interesting on its own, and it calibrates what a
    # "high" similarity score means for this particular track.
    repeats = self_similarity_regions(fingerprint)
    internal = float(np.clip(sum(r[1] for r in repeats[:3]), 0.0, 1.0))

    candidates = database.candidates_for(fingerprint, limit=max_candidates)
    log.info(
        "screening against %d of %d reference tracks",
        len(candidates), database.track_count(),
    )

    comparisons: list[tuple[str, str, SimilarityBreakdown, list[FingerprintMatch]]] = []
    for index, (track_id, _hits) in enumerate(candidates):
        reference = database.get_track(track_id)
        if reference is None:
            continue
        if progress:
            progress(reference.display_name, (index + 1) / max(len(candidates), 1))

        # Never compare a track against itself.
        try:
            same_file = Path(reference.path).resolve() == Path(analysis.source_path).resolve()
        except OSError:
            same_file = reference.path == analysis.source_path
        if same_file:
            continue

        reference_fingerprint = database.get_fingerprint(track_id)
        matches = (
            match_fingerprints(fingerprint, reference_fingerprint)
            if reference_fingerprint
            else []
        )

        breakdown = SimilarityBreakdown()
        if load_reference_analyses:
            reference_analysis = _load_cached_analysis(reference.path)
            if reference_analysis is not None:
                breakdown = compare(analysis, reference_analysis)

        # Even without a cached analysis, the timbre embedding may be stored.
        if breakdown.timbral == 0.0 and analysis.timbre is not None:
            embedding = database.get_embedding(track_id)
            if embedding is not None and embedding.size:
                from retrack.authorship.similarity import timbral_similarity

                breakdown.timbral, detail = timbral_similarity(
                    analysis.timbre.embedding, embedding
                )
                breakdown.details["timbral"] = detail

        comparisons.append((reference.display_name, reference.path, breakdown, matches))

    return build_report(
        analysis,
        fingerprint=fingerprint,
        comparisons=comparisons,
        internal_repetition=internal,
    )


def _load_cached_analysis(path: str) -> TrackAnalysis | None:
    """Load a reference's analysis from the cache, if it has one.

    Deliberately does *not* analyse on demand: screening against a fifty-track
    library would otherwise trigger fifty full analyses. Run
    ``retrack library analyze`` to populate the cache up front.
    """
    try:
        from retrack.audio.io import audio_fingerprint_key
        from retrack.config import get_settings

        settings = get_settings()
        key = audio_fingerprint_key(path)
        cache_file = settings.paths.analysis_cache(key) / "analysis.json"
        if not cache_file.exists():
            return None
        import json

        from retrack.analysis.pipeline import _from_dict

        return _from_dict(json.loads(cache_file.read_text(encoding="utf-8")))
    except Exception as exc:
        log.debug("no cached analysis for %s: %s", path, exc)
        return None
