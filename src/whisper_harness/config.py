"""Configuration loading: .env -> typed settings, plus path helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(value: str | None, default: int) -> int:
    if value is None or value.strip() == "":
        return default
    return int(value)


def _float(value: str | None, default: float) -> float:
    if value is None or value.strip() == "":
        return default
    return float(value)


def _path(value: str | None, default: Path) -> Path:
    if value is None or value.strip() == "":
        return default.expanduser()
    return Path(value.strip()).expanduser()


def _hf_token(explicit: str | None) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    cached = Path.home() / ".cache" / "huggingface" / "token"
    if cached.is_file():
        token = cached.read_text(encoding="utf-8").strip()
        if token:
            return token
    return None


@dataclass(frozen=True)
class Config:
    project_dir: Path
    output_dir: Path
    models_dir: Path
    hf_home: Path

    asr_model: str
    language: str
    device: str
    device_index: int
    compute_type: str
    beam_size: int
    vad: bool
    no_speech_threshold: float
    compression_ratio_threshold: float
    log_prob_threshold: float
    word_timestamps: bool
    split_max_chars: int
    split_max_duration: float

    diarization_enabled: bool
    diarization_model: str
    diarization_device: str
    diarization_labels_in_srt: bool
    hf_token: str | None

    cache_root: Path
    ffmpeg: str
    ffprobe: str
    output_suffix: str
    line_width: int
    srt_crlf: bool
    srt_bom: bool
    cache_audio: bool

    @property
    def asr_is_local(self) -> bool:
        return Path(self.asr_model).is_dir()

    def output_path(self, media: Path, suffix: str | None = None, ext: str = "srt") -> Path:
        suffix = suffix if suffix is not None else (self.output_suffix or f".{self.language}")
        return self.output_dir / f"{media.stem}{suffix}.{ext}"

    def cache_dir(self) -> Path:
        return self.cache_root

    def describe(self) -> str:
        rows = [
            ("project_dir", self.project_dir),
            ("output_dir", self.output_dir),
            ("models_dir", self.models_dir),
            ("hf_home", self.hf_home),
            ("asr_model", self.asr_model),
            ("asr_local", self.asr_is_local),
            ("language", self.language),
            ("device", f"{self.device}:{self.device_index}"),
            ("compute_type", self.compute_type),
            ("diarization", f"{self.diarization_enabled} ({self.diarization_model})"),
            ("cache_root", self.cache_root),
            ("hf_token", "set" if self.hf_token else "missing"),
        ]
        width = max(len(k) for k, _ in rows)
        return "\n".join(f"{k:<{width}}  {v}" for k, v in rows)


def load_config(env_file: str | Path | None = None) -> Config:
    """Load settings from .env (or the given file), falling back to env vars."""

    if env_file:
        path = Path(env_file).expanduser()
    else:
        path = Path(os.environ.get("WH_ENV_FILE", REPO_ROOT / ".env"))
    if path.is_file():
        load_dotenv(path, override=False)

    project_dir = _path(os.environ.get("PROJECT_DIR"), Path.cwd())
    output_raw = os.environ.get("OUTPUT_DIR")
    output_dir = _path(output_raw, project_dir) if output_raw else project_dir
    models_dir = _path(
        os.environ.get("MODELS_DIR"),
        Path.home() / ".cache" / "whisper-harness" / "models",
    )
    hf_home = _path(os.environ.get("HF_HOME"), models_dir / "hf")

    # Point every HF download at MODELS_DIR before any library imports it.
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub"))

    return Config(
        project_dir=project_dir,
        output_dir=output_dir,
        models_dir=models_dir,
        hf_home=hf_home,
        asr_model=os.environ.get("ASR_MODEL", "large-v3").strip(),
        language=os.environ.get("ASR_LANGUAGE", "ja").strip() or "ja",
        device=os.environ.get("ASR_DEVICE", "cuda").strip() or "cuda",
        device_index=_int(os.environ.get("ASR_DEVICE_INDEX"), 0),
        compute_type=os.environ.get("ASR_COMPUTE_TYPE", "int8_float16").strip(),
        beam_size=_int(os.environ.get("ASR_BEAM_SIZE"), 5),
        vad=_bool(os.environ.get("ASR_VAD"), True),
        no_speech_threshold=_float(os.environ.get("ASR_NO_SPEECH_THRESHOLD"), 0.6),
        compression_ratio_threshold=_float(os.environ.get("ASR_COMPRESSION_RATIO_THRESHOLD"), 2.4),
        log_prob_threshold=_float(os.environ.get("ASR_LOG_PROB_THRESHOLD"), -1.0),
        word_timestamps=_bool(os.environ.get("ASR_WORD_TIMESTAMPS"), True),
        split_max_chars=_int(os.environ.get("ASR_SPLIT_MAX_CHARS"), 42),
        split_max_duration=_float(os.environ.get("ASR_SPLIT_MAX_DURATION"), 7.0),
        diarization_enabled=_bool(os.environ.get("DIARIZATION_ENABLED"), False),
        diarization_model=os.environ.get(
            "DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1"
        ).strip(),
        diarization_device=os.environ.get("DIARIZATION_DEVICE", "cuda").strip() or "cuda",
        diarization_labels_in_srt=_bool(os.environ.get("DIARIZATION_LABELS_IN_SRT"), False),
        hf_token=_hf_token(os.environ.get("HF_TOKEN")),
        cache_root=_path(os.environ.get("CACHE_DIR"), models_dir / "cache"),
        ffmpeg=os.environ.get("FFMPEG_BIN", "ffmpeg").strip() or "ffmpeg",
        ffprobe=os.environ.get("FFPROBE_BIN", "ffprobe").strip() or "ffprobe",
        output_suffix=os.environ.get("OUTPUT_SUFFIX", "").strip(),
        line_width=_int(os.environ.get("SRT_LINE_WIDTH"), 46),
        srt_crlf=_bool(os.environ.get("SRT_CRLF"), True),
        srt_bom=_bool(os.environ.get("SRT_BOM"), False),
        cache_audio=_bool(os.environ.get("CACHE_AUDIO"), True),
    )
