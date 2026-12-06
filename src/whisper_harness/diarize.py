"""Optional pyannote diarization and speaker assignment."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from .config import Config
from .models import Segment, Turn, speaker_letter


class DiarizationError(RuntimeError):
    pass


def available() -> bool:
    try:
        return importlib.util.find_spec("pyannote.audio") is not None
    except ModuleNotFoundError:
        return False


def run(wav: Path, cfg: Config) -> list[Turn]:
    if not available():
        raise DiarizationError("pyannote.audio is not installed; run `uv sync --extra diarize`")
    try:
        import torch  # pyright: ignore[reportMissingImports]
        from pyannote.audio import Pipeline  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise DiarizationError(str(exc)) from exc

    token = cfg.hf_token
    pipeline: Any
    loader: Any = Pipeline.from_pretrained
    try:
        pipeline = loader(cfg.diarization_model, token=token)
    except TypeError:  # pyannote.audio < 3.1 uses use_auth_token
        pipeline = loader(cfg.diarization_model, use_auth_token=token)
    except Exception as exc:  # pragma: no cover - network/gate dependent
        raise DiarizationError(f"failed to load {cfg.diarization_model!r}: {exc}") from exc

    if cfg.diarization_device.startswith("cuda"):
        pipeline.to(torch.device(cfg.diarization_device))

    output: Any = pipeline(str(wav))
    annotation: Any = getattr(output, "speaker_diarization", output)

    turns: list[Turn] = []
    for turn, _, label in annotation.itertracks(yield_label=True):
        turns.append(Turn(start=float(turn.start), end=float(turn.end), label=str(label)))
    return turns


def assign_speakers(segments: list[Segment], turns: list[Turn]) -> None:
    """Attach the speaker with the largest time overlap to each segment."""

    for seg in segments:
        best_label = None
        best_overlap = 0.0
        for turn in turns:
            overlap = min(seg.end, turn.end) - max(seg.start, turn.start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_label = turn.label
        if best_label is None and turns:
            mid = (seg.start + seg.end) / 2
            best_label = min(turns, key=lambda t: abs((t.start + t.end) / 2 - mid)).label
        seg.speaker = speaker_letter(best_label) if best_label else None


def render_text(segments: list[Segment]) -> str:
    lines: list[str] = []
    for seg in segments:
        mins, secs = divmod(seg.start, 60)
        who = seg.speaker or "?"
        lines.append(f"[{who}] {int(mins):02d}:{secs:05.2f} {seg.text}")
    return "\n".join(lines) + ("\n" if lines else "")
