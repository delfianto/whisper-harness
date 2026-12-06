"""ASR post-processing: strip Whisper's favourite hallucinations and noise."""

from __future__ import annotations

import re

from .models import Segment

# Phrases Whisper invents over silence / music.
HALLUCINATION_PATTERNS = [
    r"ご視聴ありがとうございました",
    r"チャンネル登録",
    r"高評価",
    r"おやすみなさい",
    r"Thank you for watching",
    r"Thanks for watching",
    r"Subtitles by",
    r"Amara\.org",
]

_CJK = r"\u3000-\u30ff\u4e00-\u9fff\uff66-\uff9f"
_SPACE_BETWEEN_CJK = re.compile(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])")
_REPEAT_RUN = re.compile(r"(.)\1{14,}")


def clean_text(text: str) -> str:
    """Normalise spacing and punctuation artefacts from ASR output."""

    text = text.replace("\u200b", "").strip()
    text = _SPACE_BETWEEN_CJK.sub("", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?、。])", r"\1", text)
    text = re.sub(r"([,.!?])\1+", r"\1", text)
    return text.strip(" .")


def is_hallucination(text: str, max_char_ratio: float = 0.35) -> bool:
    if not text:
        return True
    for pat in HALLUCINATION_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            return True
    if _REPEAT_RUN.search(text):
        return True
    # e.g. "ええええええええええ" - very few distinct chars over a long string
    if len(text) >= 16 and len(set(text)) / len(text) < max_char_ratio:
        return True
    return False


def filter_segments(
    segments: list[Segment],
    drop_hallucinations: bool = True,
    min_duration: float = 0.15,
) -> list[Segment]:
    out: list[Segment] = []
    for seg in segments:
        seg.text = clean_text(seg.text)
        if seg.end - seg.start < min_duration:
            continue
        if drop_hallucinations and is_hallucination(seg.text):
            continue
        if out and out[-1].text == seg.text and seg.start - out[-1].end < 0.35:
            out[-1].end = seg.end
            continue
        out.append(seg)
    return out


def merge_close(segments: list[Segment], gap: float = 0.0) -> list[Segment]:
    """Optionally merge consecutive segments closer than ``gap`` seconds."""

    if gap <= 0:
        return segments
    out: list[Segment] = []
    for seg in segments:
        if (
            out
            and seg.speaker == out[-1].speaker
            and seg.start - out[-1].end <= gap
        ):
            out[-1].text = f"{out[-1].text} {seg.text}".strip()
            out[-1].end = seg.end
        else:
            out.append(seg)
    return out
