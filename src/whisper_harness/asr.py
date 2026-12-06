"""faster-whisper wrapper."""

from __future__ import annotations

import contextlib
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .models import Segment


class AsrError(RuntimeError):
    pass


def resolve_model(ref: str) -> str:
    p = Path(ref).expanduser()
    if p.is_dir():
        return str(p)
    return ref


def preload_cuda_libs() -> None:
    """Load cuBLAS/cuDNN from the nvidia pip wheels into the process.

    ctranslate2 dlopen()s libcublas.so.12 by soname; preloading them with
    RTLD_GLOBAL makes that work without exporting LD_LIBRARY_PATH.
    """

    import ctypes
    import importlib.util
    from pathlib import Path as _Path

    spec = importlib.util.find_spec("nvidia")  # namespace package from the wheels
    if spec is None or not spec.submodule_search_locations:
        return

    base = _Path(next(iter(spec.submodule_search_locations)))
    patterns = [
        "cublas/lib/libcublasLt.so.12*",
        "cublas/lib/libcublas.so.12*",
        "cudnn/lib/libcudnn.so.9*",
        "cuda_nvrtc/lib/libnvrtc.so.12*",
    ]
    for pattern in patterns:
        for lib in sorted(base.glob(pattern)):
            with contextlib.suppress(OSError):
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)


def load_model(cfg: Config) -> Any:
    if cfg.device.startswith("cuda"):
        preload_cuda_libs()

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover
        raise AsrError("faster-whisper is not installed; run `uv sync`") from exc

    model_ref = resolve_model(cfg.asr_model)
    kwargs: dict[str, Any] = {
        "device": cfg.device,
        "compute_type": cfg.compute_type,
    }
    if cfg.device.startswith("cuda"):
        kwargs["device_index"] = cfg.device_index
    try:
        return WhisperModel(model_ref, **kwargs)
    except Exception as exc:  # pragma: no cover - hardware dependent
        raise AsrError(f"failed to load ASR model {model_ref!r}: {exc}") from exc


def read_wav(path: Path) -> np.ndarray:
    """Read a mono 16-bit PCM wav into float32 samples.

    Passing the array to faster-whisper avoids PyAV version drift on the
    decode path (some av releases reject faster-whisper's kwargs).
    """

    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != WAV_CHANNELS or handle.getsampwidth() != WAV_SAMPLE_WIDTH:
            raise AsrError(f"expected mono 16-bit PCM wav, got {path}")
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


PUNCT = "。、．，！？!?…」』"
WAV_CHANNELS = 1
WAV_SAMPLE_WIDTH = 2
MAX_CUE_FACTOR = 2.0


def split_by_words(seg: Any, max_chars: int, max_duration: float) -> list[Segment]:
    """Split a long Whisper segment into cue-sized pieces using word times."""

    words = getattr(seg, "words", None)
    if not words:
        return [Segment(start=float(seg.start), end=float(seg.end), text=seg.text.strip())]

    out: list[Segment] = []
    buf: list[Any] = []
    for word in words:
        buf.append(word)
        text = "".join(w.word for w in buf).strip()
        duration = buf[-1].end - buf[0].start
        ends_sentence = text.endswith(tuple(PUNCT))
        if len(text) >= max_chars or duration >= max_duration or ends_sentence:
            out.append(Segment(start=float(buf[0].start), end=float(buf[-1].end), text=text))
            buf = []
    if buf:
        out.append(
            Segment(
                start=float(buf[0].start),
                end=float(buf[-1].end),
                text="".join(w.word for w in buf).strip(),
            )
        )
    return out


def split_proportional(seg: Any, max_chars: int, max_duration: float) -> list[Segment]:
    """Split a long segment without word timings, distributing time by length."""

    text = " ".join(seg.text.split())
    if len(text) <= max_chars:
        return [Segment(start=float(seg.start), end=float(seg.end), text=text)]

    import re

    parts = re.findall(r"[^、。，．！？!?\s]+[、。，．！？!?]?", text)
    pieces: list[str] = []
    buf = ""
    for part in parts:
        candidate = (buf + part).strip()
        if buf and len(candidate) > max_chars:
            pieces.append(buf.strip())
            buf = part
        else:
            buf = candidate
    if buf.strip():
        pieces.append(buf.strip())
    if not pieces:
        return [Segment(start=float(seg.start), end=float(seg.end), text=text)]

    total = sum(len(p) for p in pieces) or 1
    span = max(seg.end - seg.start, 0.2)
    out: list[Segment] = []
    cursor = float(seg.start)
    for piece in pieces:
        share = min(span * len(piece) / total, max_duration)
        out.append(Segment(start=cursor, end=min(cursor + share, float(seg.end)), text=piece))
        cursor += share
    return out


def transcribe(wav: Path, cfg: Config, model: Any = None) -> list[Segment]:
    model = model or load_model(cfg)
    audio = read_wav(wav)
    use_words = cfg.word_timestamps
    segments, _info = model.transcribe(
        audio,
        language=cfg.language,
        task="transcribe",
        beam_size=cfg.beam_size,
        vad_filter=cfg.vad,
        vad_parameters={"min_silence_duration_ms": 400},
        condition_on_previous_text=False,
        no_speech_threshold=cfg.no_speech_threshold,
        compression_ratio_threshold=cfg.compression_ratio_threshold,
        log_prob_threshold=cfg.log_prob_threshold,
        temperature=[0.0, 0.2, 0.4, 0.6],
        word_timestamps=use_words,
    )
    result: list[Segment] = []
    for seg in segments:
        if use_words:
            result.extend(split_by_words(seg, cfg.split_max_chars, cfg.split_max_duration))
        else:
            result.extend(split_proportional(seg, cfg.split_max_chars, cfg.split_max_duration))

    # Whisper sometimes stretches a one-word utterance across a whole musical bed;
    # clamp those so a cue can never sit on screen for minutes.
    for i, seg in enumerate(result):
        limit = cfg.split_max_duration * MAX_CUE_FACTOR
        if seg.end - seg.start <= limit:
            continue
        next_start = result[i + 1].start if i + 1 < len(result) else seg.start + limit
        seg.end = min(seg.start + cfg.split_max_duration, next_start - 0.05)
    return result
