"""faster-whisper wrapper."""

from __future__ import annotations

import wave
from pathlib import Path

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
    from pathlib import Path as _Path

    try:
        import nvidia  # namespace package provided by the wheels
    except ImportError:
        return

    base = _Path(next(iter(nvidia.__path__)))
    patterns = [
        "cublas/lib/libcublasLt.so.12*",
        "cublas/lib/libcublas.so.12*",
        "cudnn/lib/libcudnn.so.9*",
        "cuda_nvrtc/lib/libnvrtc.so.12*",
    ]
    for pattern in patterns:
        for lib in sorted(base.glob(pattern)):
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def load_model(cfg: Config):
    if cfg.device.startswith("cuda"):
        preload_cuda_libs()

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover
        raise AsrError("faster-whisper is not installed; run `uv sync`") from exc

    model_ref = resolve_model(cfg.asr_model)
    kwargs = {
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
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise AsrError(f"expected mono 16-bit PCM wav, got {path}")
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe(wav: Path, cfg: Config, model=None) -> list[Segment]:
    model = model or load_model(cfg)
    audio = read_wav(wav)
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
    )
    return [Segment(start=float(s.start), end=float(s.end), text=s.text.strip()) for s in segments]
