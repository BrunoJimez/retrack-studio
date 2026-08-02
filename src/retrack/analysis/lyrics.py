"""Lyric transcription from the vocal stem.

Uses faster-whisper (MIT, open weights) when installed. Whisper was trained on
speech, not singing, so accuracy on melodic vocals is well below its
speech benchmarks — this module sets expectations accordingly and reports
per-line confidence so the user knows which lines to trust.

Running on the *separated vocal stem* rather than the full mix is what makes
this work at all: Whisper degrades badly with loud music behind the voice.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from retrack.analysis.features import LyricLine, LyricsAnalysis
from retrack.logging_setup import get_logger
from retrack.system import deps

log = get_logger(__name__)

#: Below this, the "vocal" stem is almost certainly instrument bleed.
_MIN_VOCAL_RMS = 1e-4

#: Whisper hallucinates stock phrases on near-silent or purely musical input.
#: These are the most common ones across its training data.
_HALLUCINATIONS = {
    "thank you", "thanks for watching", "thank you for watching",
    "subscribe", "please subscribe", "bye", "you", "1", ".", "...",
    "obrigado", "obrigada", "legendas pela comunidade amara.org",
    "sous-titres réalisés par la communauté d'amara.org",
    "amara.org", "subtitles by", "www.mooji.org",
}


def _is_hallucination(text: str) -> bool:
    cleaned = re.sub(r"[^\w\s]", "", text.strip().lower())
    if not cleaned or len(cleaned) < 2:
        return True
    return cleaned in _HALLUCINATIONS or any(h in cleaned for h in ("amara.org", "subscribe"))


def looks_instrumental(y: np.ndarray, sr: int) -> tuple[bool, str]:
    """Decide whether the stem contains sung words at all.

    Two cheap tests catch most instrumental tracks before an expensive model
    runs: is there any energy, and does that energy have the spectral
    variability of speech? A vocal chop or a pad in the vocal stem is steady;
    real singing modulates constantly.
    """
    if y.size == 0:
        return True, "vocal stem is empty"

    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    if rms < _MIN_VOCAL_RMS:
        return True, f"vocal stem is silent (RMS {rms:.2e})"

    try:
        import librosa

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        # Speech has high frame-to-frame MFCC variance; sustained tones do not.
        variability = float(np.mean(np.std(np.diff(mfcc, axis=1), axis=1)))
        if variability < 4.0:
            return True, (
                f"vocal stem has speech-like variability of only {variability:.1f} — "
                "reads as a sustained tone or a chopped sample, not singing"
            )
    except Exception:
        pass
    return False, ""


def find_hooks(lines: list[LyricLine], min_repeats: int = 3) -> list[str]:
    """Lines that repeat — almost always the hook."""
    counter = Counter(
        re.sub(r"[^\w\s]", "", line.text.strip().lower())
        for line in lines
        if len(line.text.strip()) > 4
    )
    return [text for text, count in counter.most_common(6) if count >= min_repeats and text]


def transcribe_lyrics(
    y: np.ndarray,
    sr: int,
    *,
    model_size: str = "small",
    language: str | None = None,
    device: str = "cpu",
    compute_type: str | None = None,
    word_timestamps: bool = True,
) -> LyricsAnalysis:
    """Transcribe *y* (the vocal stem, mono) with faster-whisper."""
    analysis = LyricsAnalysis()

    instrumental, reason = looks_instrumental(y, sr)
    if instrumental:
        analysis.is_instrumental = True
        analysis.model = "skipped"
        log.info("lyrics: %s", reason)
        return analysis

    if not deps.has("faster_whisper"):
        analysis.model = "unavailable"
        log.info(
            "lyrics: faster-whisper is not installed — install the [ai] extra to "
            "transcribe lyrics"
        )
        return analysis

    from faster_whisper import WhisperModel

    if compute_type is None:
        compute_type = "int8_float16" if device != "cpu" else "int8"

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as exc:
        log.warning("could not load Whisper '%s' (%s); trying CPU int8", model_size, exc)
        try:
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
        except Exception as exc2:
            log.warning("Whisper unavailable: %s", exc2)
            analysis.model = "failed"
            return analysis

    # Whisper wants 16 kHz mono float32.
    audio = y.astype(np.float32)
    if sr != 16000:
        from retrack.audio.io import _resample

        audio = _resample(audio[np.newaxis, :], sr, 16000)[0]

    try:
        segments, info = model.transcribe(
            audio,
            language=language,
            word_timestamps=word_timestamps,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 700},
            beam_size=5,
            condition_on_previous_text=False,  # reduces hallucination loops
        )
    except Exception as exc:
        log.warning("Whisper transcription failed: %s", exc)
        analysis.model = "failed"
        return analysis

    analysis.language = getattr(info, "language", "unknown") or "unknown"
    analysis.language_confidence = float(getattr(info, "language_probability", 0.0) or 0.0)
    analysis.model = f"faster-whisper:{model_size}"

    lines: list[LyricLine] = []
    for segment in segments:
        text = (segment.text or "").strip()
        if not text or _is_hallucination(text):
            continue
        # avg_logprob is a log probability; map it to a rough 0-1 confidence.
        confidence = float(np.clip(np.exp(getattr(segment, "avg_logprob", -1.0)), 0.0, 1.0))
        no_speech = float(getattr(segment, "no_speech_prob", 0.0) or 0.0)
        if no_speech > 0.75:
            continue

        words = []
        for word in getattr(segment, "words", None) or []:
            words.append({
                "text": word.word,
                "start": round(float(word.start), 3),
                "end": round(float(word.end), 3),
                "probability": round(float(getattr(word, "probability", 0.0)), 3),
            })

        lines.append(
            LyricLine(
                start=float(segment.start),
                end=float(segment.end),
                text=text,
                confidence=confidence,
                words=words,
            )
        )

    analysis.lines = lines
    analysis.word_count = sum(len(line.text.split()) for line in lines)
    analysis.is_instrumental = analysis.word_count < 8
    analysis.hook_candidates = find_hooks(lines)

    log.info(
        "lyrics: %d lines, %d words, language %s (%.0f%%)%s",
        len(lines), analysis.word_count, analysis.language,
        analysis.language_confidence * 100,
        " — treated as instrumental" if analysis.is_instrumental else "",
    )
    return analysis
