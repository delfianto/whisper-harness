"""SRT rendering: timestamp formatting, wrapping, writer."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .models import Segment


def fmt_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    total_ms = round(seconds * 1000)
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def wrap_text(text: str, width: int = 46) -> list[str]:
    text = " ".join(text.split())
    if len(text) <= width or " " not in text:
        return [text]
    words = text.split(" ")
    best: tuple[str, str] | None = None
    best_score = float("inf")
    for i in range(1, len(words)):
        a = " ".join(words[:i])
        b = " ".join(words[i:])
        score = abs(len(a) - len(b)) + (8 * (len(a) - width) if len(a) > width else 0)
        if score < best_score:
            best, best_score = (a, b), score
    return [best[0], best[1]] if best else [text]


def render_srt(
    segments: Iterable[Segment],
    line_width: int = 46,
    speaker_prefix: bool = False,
) -> str:
    blocks: list[str] = []
    for n, seg in enumerate(segments, 1):
        text = seg.text.strip()
        if not text:
            continue
        if speaker_prefix and seg.speaker:
            text = f"[{seg.speaker}] {text}"
        lines = wrap_text(text, line_width)
        blocks.append(
            f"{n}\n{fmt_timestamp(seg.start)} --> {fmt_timestamp(seg.end)}\n" + "\n".join(lines)
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_srt(  # noqa: PLR0913
    segments: Iterable[Segment],
    path: Path,
    *,
    line_width: int = 46,
    speaker_prefix: bool = False,
    crlf: bool = True,
    bom: bool = False,
) -> Path:
    body = render_srt(segments, line_width=line_width, speaker_prefix=speaker_prefix)
    if crlf:
        body = body.replace("\n", "\r\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = body.encode("utf-8")
    if bom:
        data = b"\xef\xbb\xbf" + data
    path.write_bytes(data)
    return path
