# whisper-harness

Batch ASR + speaker-diarization harness for films, episodes and other long media that
Whisper alone struggles with (crosstalk, music beds, overlapping voices).

It wraps `faster-whisper` (default: a Japanese-tuned kotoba-whisper, but any Whisper
model works), optional `pyannote` diarization, and a small post-processing pass that
drops the usual ASR hallucinations. Output is plain SRT plus a JSON transcript.

## What it does

```
media ──ffmpeg──> 16 kHz mono wav ──faster-whisper──> segments
                                        │
                                        ├── optional pyannote diarization
                                        ├── hallucination filter
                                        └── SRT + JSON (+ speaker-split txt)
```

- **Model directory and project directory come from `.env`** — nothing is hard-coded.
- Audio is cached next to the project (`/.harness-cache`) so re-runs are instant.
- Diarization is optional and lazy: the tool imports `pyannote.audio` only when asked.
- Speaker labels are attached to segments by maximum overlap and can be prefixed into
  the SRT (`[A] ...`) or kept only in the JSON/txt.

## Install

```sh
cd whisper-harness
cp .env.example .env              # then edit paths

uv sync                            # core: faster-whisper (CPU/GPU)
uv sync --extra cuda12             # + cuBLAS/cuDNN wheels for the GPU path
uv sync --extra diarize            # + pyannote.audio
# or simply:
uv sync --all-extras
```

The `cuda12` extra is only needed when `ASR_DEVICE=cuda` and the system does not
already provide `libcublas.so.12`; the harness preloads the wheels itself, so no
`LD_LIBRARY_PATH` juggling is required.

Requires `ffmpeg`/`ffprobe` on `PATH` (or set `FFMPEG_BIN` / `FFPROBE_BIN`).

## Model layout

`MODELS_DIR` is the single root for everything downloadable:

```
/mnt/sata1/models/whisper-harness/
├── asr/
│   └── kotoba-whisper-v2.0-faster/   # local CTranslate2 model
├── hf/                               # HF cache (pyannote, tokenizers, ...)
└── ...
```

Point `ASR_MODEL` at a directory like the one above, or leave a plain size name
(`large-v3`) to let faster-whisper manage it.

## Configure

Everything is read from `.env` (see `.env.example` for the full list):

| variable | meaning |
|---|---|
| `PROJECT_DIR` | where the media lives and where output lands by default |
| `OUTPUT_DIR` | optional override for output location |
| `MODELS_DIR` | root for locally stored models and the HF cache |
| `HF_HOME` | defaults to `$MODELS_DIR/hf` |
| `ASR_MODEL` | local model directory (e.g. `.../asr/kotoba-whisper-v2.0-faster`) or a Whisper size name |
| `ASR_LANGUAGE` | `ja`, `en`, … |
| `ASR_DEVICE` / `ASR_DEVICE_INDEX` | `cuda`/`cpu`, GPU index |
| `ASR_COMPUTE_TYPE` | `int8_float16` (fast), `float16`, `int8`, `float32` |
| `DIARIZATION_ENABLED` | `true` to run pyannote by default |
| `DIARIZATION_MODEL` | `pyannote/speaker-diarization-3.1` etc. |
| `HF_TOKEN` | optional; falls back to `~/.cache/huggingface/token` |

## Use

```sh
# check resolved config, paths and ffmpeg
whisper-harness doctor

# transcribe one file -> PROJECT_DIR/<stem>.ja.srt + .json
whisper-harness run /path/to/film.mp4

# same, but also diarize and prefix speaker labels
whisper-harness run film.mp4 --diarize

# ASR only, custom model / language / output dir
whisper-harness asr film.mp4 --language ja --model large-v3 --out-dir /tmp/out

# diarization only -> <stem>.diarized.txt
whisper-harness diarize film.mp4
```

Handy flags: `--suffix` (defaults to the language, e.g. `.ja`), `--line-width`,
`--no-vad`, `--keep-audio`, `--merge-gap` (join segments closer than N seconds).

## Outputs

| file | content |
|---|---|
| `<stem>.<suffix>.srt` | subtitles, capped at two wrapped lines |
| `<stem>.<suffix>.json` | segments with start/end/text/speaker |
| `<stem>.diarized.txt` | speaker-split transcript (only with `--diarize`) |

## Model choice

- `large-v3` / `large-v3-turbo`: densest timestamps, best general accuracy.
- `kotoba-whisper-v2.0-faster`: 4–5× faster on Japanese and cleaner kana, but tends to
  merge long stretches into one cue (the splitter re-cuts anything over
  `ASR_SPLIT_MAX_CHARS` / `ASR_SPLIT_MAX_DURATION`).
- `ASR_WORD_TIMESTAMPS=true` gives real word-level splits, but some CTranslate2 builds
  fail on alignment heads (segfault / bad_alloc). Leave it off unless you tested it.

## Notes on quality

No ASR model fixes overlapping speech. The harness is deliberately built so that the
pieces can be swapped: model, diarizer, post-processing. On dense crosstalk expect the
transcript to stay approximate — the tool flags obvious hallucination loops instead of
pretending they are dialogue.

## Development

Contributor/agent rules live in [AGENTS.md](AGENTS.md). The gates are:

```sh
uv run ruff check .
uv run ruff format --check .
uv run basedpyright      # strict; 0 errors required
uv run pytest -q
```

CI runs the same commands (`.github/workflows/ci.yml`). Add a `.env` for local runs;
tests never touch the network, a GPU, or your media directory.
