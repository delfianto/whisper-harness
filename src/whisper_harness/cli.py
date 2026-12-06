"""Command line interface."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import __version__
from . import diarize as diarizer
from .asr import AsrError, load_model, transcribe
from .config import Config, load_config
from .media import MediaError, MediaInfo, extract_audio, probe
from .models import Segment
from .postprocess import filter_segments, merge_close
from .srt import write_srt


def _resolve_media(value: str, cfg: Config) -> Path:
    p = Path(value).expanduser()
    if not p.is_file() and not p.is_absolute():
        alt = cfg.project_dir / p
        if alt.is_file():
            return alt
    return p


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisper-harness",
        description="ASR + diarization harness for long media.",
    )
    parser.add_argument("--env", help="path to .env (default: repo root .env)")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--language", help="ASR language (default from .env)")
    common.add_argument("--model", help="model path or Whisper size (default from .env)")
    common.add_argument("--out-dir", help="output directory (default from .env)")
    common.add_argument("--suffix", help="output suffix, e.g. .ja (default: .<language>)")
    common.add_argument("--line-width", type=int, help="SRT wrap width")
    common.add_argument(
        "--merge-gap", type=float, default=0.0, help="merge segments closer than N seconds"
    )
    common.add_argument("--keep-audio", action="store_true", help="keep extracted wav")
    common.add_argument("--no-cache", action="store_true", help="re-extract audio")

    run = sub.add_parser("run", parents=[common], help="transcribe (+ optional diarization)")
    run.add_argument("media")
    run.add_argument("--diarize", dest="diarize", action="store_true", default=None)
    run.add_argument("--no-diarize", dest="diarize", action="store_false")
    run.add_argument(
        "--labels",
        dest="labels",
        action="store_true",
        default=None,
        help="prefix [A] speaker labels into the SRT",
    )
    run.set_defaults(func=_cmd_run)

    asr = sub.add_parser("asr", parents=[common], help="transcribe only")
    asr.add_argument("media")
    asr.set_defaults(func=_cmd_asr)

    dia = sub.add_parser("diarize", parents=[common], help="diarize only")
    dia.add_argument("media")
    dia.set_defaults(func=_cmd_diarize)

    doc = sub.add_parser("doctor", help="show resolved config and environment checks")
    doc.set_defaults(func=_cmd_doctor)

    return parser


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    import os

    if getattr(args, "language", None):
        os.environ["ASR_LANGUAGE"] = args.language
    if getattr(args, "model", None):
        os.environ["ASR_MODEL"] = args.model
    if getattr(args, "out_dir", None):
        os.environ["OUTPUT_DIR"] = args.out_dir
    if args.command == "doctor":
        return cfg
    return load_config(args.env)


def _prepare(args: argparse.Namespace, cfg: Config) -> tuple[Path, MediaInfo, Path]:
    media = _resolve_media(args.media, cfg)
    info = probe(media, cfg.ffprobe)
    if not info.has_audio:
        raise MediaError(f"no audio stream in {media}")
    wav = extract_audio(
        media,
        cache_dir=cfg.cache_dir(),
        ffmpeg=cfg.ffmpeg,
        cache=cfg.cache_audio and not args.no_cache,
    )
    return media, info, wav


def _write_outputs(
    segments: list[Segment],
    media: Path,
    cfg: Config,
    args: argparse.Namespace,
    labels: bool,
) -> dict[str, Path]:
    suffix = args.suffix if args.suffix is not None else (cfg.output_suffix or f".{cfg.language}")
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    srt_path = out_dir / f"{media.stem}{suffix}.srt"
    json_path = out_dir / f"{media.stem}{suffix}.json"
    width = args.line_width or cfg.line_width

    write_srt(
        segments,
        srt_path,
        line_width=width,
        speaker_prefix=labels,
        crlf=cfg.srt_crlf,
        bom=cfg.srt_bom,
    )
    json_path.write_text(
        json.dumps([s.as_dict() for s in segments], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return {"srt": srt_path, "json": json_path}


def _cmd_run(args: argparse.Namespace, cfg: Config) -> int:
    cfg = _apply_overrides(cfg, args)
    media, info, wav = _prepare(args, cfg)

    print(f"media   {media} ({info.duration / 60:.1f} min)")
    print(f"audio   {wav}")
    model = load_model(cfg)
    segments = filter_segments(transcribe(wav, cfg, model))
    print(f"asr     {len(segments)} segments")

    want_diar = cfg.diarization_enabled if args.diarize is None else args.diarize
    labels = cfg.diarization_labels_in_srt if args.labels is None else args.labels

    if want_diar:
        turns = diarizer.run(wav, cfg)
        diarizer.assign_speakers(segments, turns)
        out_dir = Path(args.out_dir).expanduser() if args.out_dir else cfg.output_dir
        txt_path = out_dir / f"{media.stem}.diarized.txt"
        txt_path.write_text(diarizer.render_text(segments), encoding="utf-8")
        print(f"diar    {len(turns)} turns -> {txt_path}")

    segments = merge_close(segments, args.merge_gap)
    paths = _write_outputs(segments, media, cfg, args, labels)
    for kind, path in paths.items():
        print(f"{kind:<7} {path}")
    return 0


def _cmd_asr(args: argparse.Namespace, cfg: Config) -> int:
    cfg = _apply_overrides(cfg, args)
    media, info, wav = _prepare(args, cfg)
    print(f"media   {media} ({info.duration / 60:.1f} min)")
    segments = filter_segments(transcribe(wav, cfg))
    segments = merge_close(segments, args.merge_gap)
    print(f"asr     {len(segments)} segments")
    for kind, path in _write_outputs(segments, media, cfg, args, labels=False).items():
        print(f"{kind:<7} {path}")
    return 0


def _cmd_diarize(args: argparse.Namespace, cfg: Config) -> int:
    cfg = _apply_overrides(cfg, args)
    media, info, wav = _prepare(args, cfg)
    print(f"media   {media} ({info.duration / 60:.1f} min)")
    turns = diarizer.run(wav, cfg)
    print(f"diar    {len(turns)} turns")
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{media.stem}.turns.json"
    payload = [{"start": t.start, "end": t.end, "label": t.label} for t in turns]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"turns   {path}")
    return 0


def _cmd_doctor(_args: argparse.Namespace, cfg: Config) -> int:
    print(cfg.describe())
    print()
    checks = [
        ("ffmpeg", shutil.which(cfg.ffmpeg) is not None),
        ("ffprobe", shutil.which(cfg.ffprobe) is not None),
        ("project_dir exists", cfg.project_dir.is_dir()),
        ("output_dir exists", cfg.output_dir.is_dir()),
        ("models_dir exists", cfg.models_dir.is_dir()),
        ("asr model path", cfg.asr_is_local and Path(cfg.asr_model).is_dir()),
        ("pyannote installed", diarizer.available()),
    ]
    width = max(len(k) for k, _ in checks)
    for name, ok in checks:
        print(f"{name:<{width}}  {'ok' if ok else 'missing'}")
    return 0 if all(ok for name, ok in checks if name != "pyannote installed") else 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.env)
    try:
        return args.func(args, cfg)
    except (MediaError, AsrError, diarizer.DiarizationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
