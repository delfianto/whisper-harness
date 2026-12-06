"""Small shared data types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None

    def as_dict(self) -> dict:
        d = {"start": round(self.start, 3), "end": round(self.end, 3), "text": self.text}
        if self.speaker:
            d["speaker"] = self.speaker
        return d


@dataclass
class Turn:
    start: float
    end: float
    label: str = field(default="")


def speaker_letter(label: str) -> str:
    """SPEAKER_00 -> A, SPEAKER_01 -> B ... fall back to the raw label."""

    tail = label.rsplit("_", 1)[-1]
    if tail.isdigit():
        idx = int(tail)
        if 0 <= idx < 26:
            return chr(ord("A") + idx)
    return label
