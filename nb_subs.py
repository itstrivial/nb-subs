"""nb-subs - Norwegian Bokmål video/audio -> subtitles (.SRT).
Local after first model download.

Usage: nb-subs <input> [--out DIR] [--device auto|cpu|cuda] [--force]

Pipeline:
    input file
        -> load_audio_16k_mono   (ffmpeg subprocess -> numpy)
    np.ndarray (float32, 16 kHz mono)
        -> transcribe_and_align  (whisperx ASR + wav2vec2 forced alignment)
    list[dict]   word-level timings
        -> chunk_to_srt          (cue chunker: <=42 chars/line, <=2 lines, 0.8-6s, <=17 CPS)
    str (SRT content)
    <stem>.no.srt
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import logging
import math
import shutil
import subprocess
import sys
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

__version__ = "0.0.1"


def _quiet_warnings() -> None:
    """Suppress known-noisy logs/warnings from deps. Must run before whisperx
    or pyannote is imported."""
    # Drop whisperx.vads INFO chatter.
    logging.getLogger("whisperx.vads").setLevel(logging.WARNING)
    # Pyannote's Windows-only torchcodec import warning (pyannote falls back cleanly).
    warnings.filterwarnings(
        "ignore",
        message=r"[\s\S]*torchcodec is not installed correctly[\s\S]*",
        category=UserWarning,
    )
    # Pyannote disables CUDA TF32 each run for reproducibility; informational.
    warnings.filterwarnings(
        "ignore",
        message=r"TensorFloat-32 \(TF32\) has been disabled.*",
    )


# Force UTF-8 stdout on Windows so Norwegian chars don't crash print().
# (sys.stdout is typed as TextIO in stubs but is a TextIOWrapper at runtime.)
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)  # type: ignore[attr-defined]

ASR_MODEL = "NbAiLab/nb-whisper-large"
ALIGN_MODEL = "NbAiLab/nb-wav2vec2-1b-bokmaal-v2"
# Pinned commit SHAs.
ASR_REVISION: str | None = "8c6249fdeeb4dcd05e5735a4c39640607eb6e4ac"
ALIGN_REVISION: str | None = "58a6eb5d7927c378f5d2785bc865756c9ae273ae"
LANGUAGE = "no"
SUPPORTED_EXTS = {".mp3", ".mp4", ".mkv", ".webm", ".wav", ".m4a", ".opus", ".ogg", ".flac"}
CACHE_DIR = Path.home() / ".cache" / "nb-subs" / "models"

# SRT chunker rules (subtitle readability):
MAX_CHARS_PER_LINE = 42
MAX_LINES = 2
MAX_CHARS = MAX_CHARS_PER_LINE * MAX_LINES  # 84
MAX_DUR = 6.0
MIN_DUR = 0.8
MAX_CPS = 17.0
MAX_WORD_DUR = 2.0
PAUSE_BREAK = 0.7
SENTENCE_END = ".!?"
CUE_GAP = 0.05


@contextlib.contextmanager
def _progress(label: str, hint: str = ""):
    """Indeterminate spinner with elapsed time. Use for black-box phases like
    model loading where there's no progress hook. Optional `hint` shows during
    the spin (e.g. "this may take a moment") but is dropped from the done line
    so the final state stays clean. Falls back to plain prints when stdout
    isn't a TTY."""
    t0 = time.time()
    full = f"{label} ({hint})" if hint else label
    interactive = sys.stdout.isatty()
    stop = threading.Event()
    worker = None

    if interactive:
        def tick():
            chars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
            i = 0
            while not stop.is_set():
                sys.stdout.write(f"\r{full} {chars[i % len(chars)]} {time.time() - t0:.1f}s ")
                sys.stdout.flush()
                i += 1
                time.sleep(0.1)
        worker = threading.Thread(target=tick, daemon=True)
        worker.start()
    else:
        print(f"{full}...", flush=True)

    ok = False
    try:
        yield
        ok = True
    finally:
        stop.set()
        if worker is not None:
            worker.join(timeout=0.5)
        verb = "done in" if ok else "interrupted after"
        elapsed = f"{time.time() - t0:.1f}s"
        # \033[K clears to end of line so the final message overwrites the
        # longer "(hint)" tail without leftover characters.
        if interactive:
            sys.stdout.write(f"\r{label} {verb} {elapsed}.\033[K\n")
            sys.stdout.flush()
        else:
            print(f"  {label} {verb} {elapsed}.", flush=True)


def load_audio_16k_mono(path: Path) -> np.ndarray:
    """Decode any media file to 16 kHz mono float32 via bundled ffmpeg.

    Uses imageio_ffmpeg's bundled binary so users don't need ffmpeg on PATH
    (whisperx.load_audio shells out to "ffmpeg" which fails on Windows installs).
    """
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-nostdin", "-threads", "0", "-i", str(path),
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le",
        "-ar", "16000", "-",
    ]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        lines = (e.stderr or b"").decode("utf-8", errors="replace").strip().splitlines()
        msg = lines[-1] if lines else "unknown error"
        print(f"Error: ffmpeg could not decode {path.name}: {msg}.", file=sys.stderr)
        sys.exit(3)
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0

def ensure_asr_model() -> Path:
    """Download nb-whisper-large weights and arrange the layout whisperx expects.

    The HF repo has tokenizer.json + preprocessor_config.json at the root and
    CT2 weights in `ct2/`. faster-whisper insists those configs live INSIDE
    `ct2/` next to model.bin, so we copy them in after download.
    """
    name = ASR_MODEL.split("/")[-1]
    out = CACHE_DIR / name
    ready = out / "ready"
    ct2 = out / "ct2"
    required = [ct2 / "model.bin", ct2 / "tokenizer.json", ct2 / "preprocessor_config.json"]
    if ready.exists() and all(p.exists() for p in required):
        return ct2

    from huggingface_hub import snapshot_download
    print(f"First-run setup: downloading audio recognition model {ASR_MODEL} (~6 GB).")
    print(f"  Cached to {out}.")
    print("  Future runs reuse the cached weights and start in seconds.")
    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        ASR_MODEL,
        revision=ASR_REVISION,
        allow_patterns=["ct2/*", "tokenizer.json", "preprocessor_config.json"],
        local_dir=str(out),
    )
    for fname in ("tokenizer.json", "preprocessor_config.json"):
        shutil.copy2(out / fname, ct2 / fname)

    ready.write_text(f"prepared at {datetime.now().isoformat()}\n", encoding="utf-8")
    return ct2


def _cache_size_gb() -> float:
    """Total cache size in GB. Returns 0.0 if the cache dir is missing."""
    if not CACHE_DIR.exists():
        return 0.0
    total = sum(p.stat().st_size for p in CACHE_DIR.rglob("*") if p.is_file())
    return total / (1024**3)


def clean_cache(assume_yes: bool = False) -> int:
    """Delete cached model weights and reclaim disk space."""
    if not CACHE_DIR.exists():
        print(f"No cache to clean ({CACHE_DIR} does not exist).")
        return 0
    size_gb = _cache_size_gb()
    print(f"Cache: {CACHE_DIR} ({size_gb:.2f} GB)")
    if not assume_yes:
        if not sys.stdin.isatty():
            print("Error: --clean needs --yes when stdin is not a terminal.", file=sys.stderr)
            return 2
        try:
            reply = input("Delete? [y/N] ").strip().lower()
        except EOFError:
            print()
            return 1
        if reply not in ("y", "yes"):
            print("Aborted.")
            return 1
    print(f"Removing {CACHE_DIR}...")
    shutil.rmtree(CACHE_DIR)
    with contextlib.suppress(OSError):
        CACHE_DIR.parent.rmdir()
    print(f"[OK] Reclaimed {size_gb:.2f} GB.")
    return 0


def doctor() -> int:
    """Print environment diagnostics. First thing to paste into a bug report."""
    import platform

    print(f"nb-subs {__version__}")
    print(f"  Python:    {sys.version.split()[0]} ({sys.executable})")
    print(f"  Platform:  {platform.platform()}")

    uv = shutil.which("uv")
    if uv:
        try:
            ver = subprocess.run([uv, "--version"], capture_output=True, text=True, check=True).stdout.strip()
            print(f"  uv:        {ver} ({uv})")
        except (subprocess.CalledProcessError, OSError):
            print(f"  uv:        present at {uv} (version unknown)")
    else:
        print("  uv:        not on PATH")

    try:
        import imageio_ffmpeg
        print(f"  ffmpeg:    bundled at {imageio_ffmpeg.get_ffmpeg_exe()}")
    except Exception as e:
        print(f"  ffmpeg:    bundled lookup failed ({e})")

    try:
        import torch
        if torch.cuda.is_available():
            print(f"  CUDA:      {torch.version.cuda} ({torch.cuda.get_device_name(0)})")
        else:
            print("  CUDA:      not available (will run on CPU)")
    except ImportError:
        print("  CUDA:      torch not installed")

    print(f"  Cache:     {CACHE_DIR}")
    if not CACHE_DIR.exists():
        print("    (no cache yet — first run will download ~10 GB)")
    else:
        print(f"    size: {_cache_size_gb():.2f} GB")
        for model in (ASR_MODEL, ALIGN_MODEL):
            name = model.split("/")[-1]
            d = CACHE_DIR / name
            if (d / "ready").exists():
                print(f"    {name}: ready")
            elif d.exists():
                print(f"    {name}: incomplete (re-run will resume)")
            else:
                print(f"    {name}: not downloaded")
    return 0


def ensure_align_model() -> Path:
    """Download wav2vec2 alignment weights into CACHE_DIR for offline reuse.

    Without this, whisperx.load_align_model hits HuggingFace on every run.
    """
    name = ALIGN_MODEL.split("/")[-1]
    out = CACHE_DIR / name
    ready = out / "ready"
    required_names = [
        "config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "vocab.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]
    optional_names = ["added_tokens.json", "alphabet.json"]
    if ready.exists() and all((out / name).exists() for name in required_names):
        return out

    from huggingface_hub import snapshot_download
    print(f"First-run setup: downloading word alignment model {ALIGN_MODEL} (~3.6 GB).")
    print(f"  Cached to {out}.")
    out.mkdir(parents=True, exist_ok=True)
    # Skip pytorch_model.bin (duplicate of safetensors; transformers prefers safetensors)
    # and language_model/ (KenLM, ~4 GB, not used by whisperx forced alignment).
    snapshot_download(
        ALIGN_MODEL,
        revision=ALIGN_REVISION,
        allow_patterns=required_names + optional_names,
        local_dir=str(out),
    )
    ready.write_text(f"prepared at {datetime.now().isoformat()}\n", encoding="utf-8")
    return out

def transcribe_and_align(audio: np.ndarray, device_choice: str = "auto") -> list[dict]:
    """Run nb-whisper ASR then wav2vec2 forced alignment. Returns word-level segments.

    CRITICAL: del + gc + torch.cuda.empty_cache() between models. On 6 GB VRAM
    the alignment model OOMs if the ASR model is still resident.
    """
    asr_dir = ensure_asr_model()

    import torch
    import whisperx

    if device_choice == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_choice
        if device == "cuda" and not torch.cuda.is_available():
            print("Error: --device cuda requested but CUDA is not available.", file=sys.stderr)
            sys.exit(2)
    compute_type = "int8_float16" if device == "cuda" else "int8"
    print(f"Device: {device} ({compute_type})")

    with _progress("Loading audio recognition model", hint="this may take a moment"):
        asr = whisperx.load_model(
            whisper_arch=str(asr_dir),
            device=device,
            compute_type=compute_type,
            language=LANGUAGE,
            asr_options={
                "beam_size": 5,
                "condition_on_previous_text": False,
                "temperatures": [0.0, 0.2, 0.4, 0.6],  # cap at 0.6 to limit hallucination
            },
        )
    print("Transcribing...")
    t0 = time.time()
    result = asr.transcribe(audio, batch_size=4, print_progress=True)
    print(f"  Transcribed in {time.time() - t0:.1f}s.")

    del asr
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    align_dir = ensure_align_model()
    with _progress("Loading word alignment model", hint="this may take a moment"):
        align_model, metadata = whisperx.load_align_model(
            language_code=LANGUAGE,
            device=device,
            model_name=str(align_dir),
        )
    print("Aligning words...")
    t0 = time.time()
    aligned = whisperx.align(
        result["segments"], align_model, metadata, audio, device,
        return_char_alignments=False,
        print_progress=True,
    )
    print(f"  Aligned in {time.time() - t0:.1f}s.")

    del align_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return aligned["segments"]

def fmt_ts(t: float) -> str:
    ms = max(0, round(t * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def collect_words(segments: list[dict]) -> list[dict]:
    """Flatten word list. Distribute unaligned words proportionally across the parent segment.

    Also clamp anomalous word durations: the wav2vec2 aligner can return end-start
    values of several seconds for a single short word, which then forms a cue
    longer than MAX_DUR. Cap each word at MAX_WORD_DUR.
    """
    out = []
    for seg in segments:
        seg_start = float(seg.get("start", 0.0))
        seg_end = float(seg.get("end", seg_start))
        seg_span = max(seg_end - seg_start, 0.0)
        words = [w for w in seg.get("words", []) if w.get("word", "").strip()]
        n = len(words)
        for idx, w in enumerate(words):
            text = w["word"].strip()
            start = w.get("start")
            end = w.get("end")
            if start is None or end is None:
                if seg_span > 0 and n > 0:
                    frac_a = idx / n
                    frac_b = (idx + 1) / n
                    start = seg_start + frac_a * seg_span
                    end = seg_start + frac_b * seg_span
                else:
                    start = seg_start + idx * 0.1
                    end = start + 0.1
            start = max(0.0, float(start))
            end = max(start + 0.05, float(end))
            if end - start > MAX_WORD_DUR:
                end = start + MAX_WORD_DUR
            out.append({"text": text, "start": start, "end": end})
    return out


def wrap_two_lines(text: str) -> str:
    if len(text) <= MAX_CHARS_PER_LINE:
        return text
    words = text.split()
    if len(words) < 2:
        return text
    balanced = None
    fallback = None
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        if len(l1) <= MAX_CHARS_PER_LINE and len(l2) <= MAX_CHARS_PER_LINE:
            score = abs(len(l1) - len(l2))
            if balanced is None or score < balanced[0]:
                balanced = (score, l1, l2)
        elif len(l1) <= MAX_CHARS_PER_LINE:
            fallback = (l1, l2)
    if balanced is not None:
        return f"{balanced[1]}\n{balanced[2]}"
    if fallback is not None:
        return f"{fallback[0]}\n{fallback[1]}"
    return text


def chunk(words: list[dict]) -> list[dict]:
    cues, cur = [], []
    cur_chars = 0

    def flush():
        nonlocal cur_chars
        if not cur:
            return
        text = " ".join(w["text"] for w in cur).strip()
        for p in ",.!?;:":
            text = text.replace(f" {p}", p)
        cues.append({"text": text, "start": cur[0]["start"], "end": cur[-1]["end"]})
        cur.clear()
        cur_chars = 0

    for w in words:
        w_len = len(w["text"])
        if not cur:
            cur.append(w)
            cur_chars = w_len
            continue
        prev = cur[-1]
        prospective_chars = cur_chars + 1 + w_len
        prospective_dur = w["end"] - cur[0]["start"]
        prospective_cps = prospective_chars / max(prospective_dur, 0.01)
        pause = w["start"] - prev["end"]
        prev_last_char = prev["text"][-1] if prev["text"] else ""
        will_break = (
            prospective_chars > MAX_CHARS
            or prospective_dur > MAX_DUR
            or pause > PAUSE_BREAK
            or prev_last_char in SENTENCE_END
            or (len(cur) >= 2 and prospective_cps > MAX_CPS)
        )
        if will_break:
            flush()
            cur.append(w)
            cur_chars = w_len
        else:
            cur.append(w)
            cur_chars = prospective_chars
    flush()
    return cues


def merge_orphans(cues: list[dict]) -> list[dict]:
    def merged(a: dict, b: dict) -> dict | None:
        text = (a["text"] + " " + b["text"]).strip()
        dur = b["end"] - a["start"]
        if len(text) > MAX_CHARS or dur > MAX_DUR:
            return None
        return {"text": text, "start": a["start"], "end": b["end"]}

    out, i = [], 0
    while i < len(cues):
        c = cues[i]
        if c["end"] - c["start"] < MIN_DUR:
            if out and (m := merged(out[-1], c)):
                out[-1] = m
                i += 1
                continue
            if i + 1 < len(cues) and (m := merged(c, cues[i + 1])):
                cues[i + 1] = m
                i += 1
                continue
        out.append(c)
        i += 1
    return out


def enforce_cps_and_min_dur(cues: list[dict]) -> list[dict]:
    """Extend short cues and stretch fast ones, clamped to never overlap the next cue."""
    out = []
    for i, c in enumerate(cues):
        start = c["start"]
        end = c["end"]
        chars = len(c["text"])
        next_start = cues[i + 1]["start"] - CUE_GAP if i + 1 < len(cues) else math.inf

        dur = end - start
        if dur < MIN_DUR:
            end = min(start + MIN_DUR, next_start)
            dur = end - start

        cps = chars / max(dur, 0.01)
        if cps > MAX_CPS:
            target_end = start + min(chars / MAX_CPS, MAX_DUR)
            end = min(target_end, next_start)
        end = max(end, start)
        out.append({**c, "start": start, "end": end})
    return out


def cues_to_srt(cues: list[dict]) -> str:
    out = []
    for i, c in enumerate(cues, 1):
        out.append(f"{i}\n{fmt_ts(c['start'])} --> {fmt_ts(c['end'])}\n{wrap_two_lines(c['text'])}\n")
    return "\n".join(out)


def chunk_to_srt(segments: list[dict]) -> tuple[str, list[dict]]:
    words = collect_words(segments)
    cues = chunk(words)
    cues = merge_orphans(cues)
    cues = enforce_cps_and_min_dur(cues)
    return cues_to_srt(cues), cues


def main() -> int:
    p = argparse.ArgumentParser(
        prog="nb-subs",
        description="Norwegian video/audio -> SRT subtitles. Runs locally.",
    )
    p.add_argument("input", type=Path, nargs="?", help="Path to media file")
    p.add_argument("-o", "--out", type=Path, default=None,
                   help="Output directory (default: same as input)")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="Compute device (default: auto-detect)")
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing output file")
    p.add_argument("--clean", action="store_true",
                   help="Delete cached model weights (~10 GB) and exit")
    p.add_argument("--doctor", action="store_true",
                   help="Print environment diagnostics and exit")
    p.add_argument("--debug", action="store_true",
                   help="Surface noisy warnings normally filtered (torchcodec, TF32, vads)")
    p.add_argument("-y", "--yes", action="store_true",
                   help="Skip confirmation prompts (pairs with --clean)")
    p.add_argument("--version", action="version", version=f"nb-subs {__version__}")
    args = p.parse_args()

    if not args.debug:
        _quiet_warnings()

    if args.clean:
        return clean_cache(assume_yes=args.yes)

    if args.doctor:
        return doctor()

    if args.input is None:
        p.error("the following arguments are required: input (or use --clean / --doctor)")

    if not args.input.is_file():
        print(f"Error: {args.input} is not a file.", file=sys.stderr)
        return 2
    if args.input.suffix.lower() not in SUPPORTED_EXTS:
        print(
            f"Error: {args.input.suffix} is not supported. Use one of: "
            f"{', '.join(sorted(SUPPORTED_EXTS))}.",
            file=sys.stderr,
        )
        return 2

    out_dir = args.out if args.out else args.input.parent
    out_path = out_dir / f"{args.input.stem}.no.srt"

    if out_path.exists() and not args.force:
        print(f"Error: {out_path} already exists. Use --force to overwrite.", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input: {args.input.name}")
    audio = load_audio_16k_mono(args.input)
    print(f"  Duration: {len(audio) / 16000:.1f}s")

    segments = transcribe_and_align(audio, args.device)

    print(f"Writing {out_path.name}...")
    srt_text, cues = chunk_to_srt(segments)
    out_path.write_bytes(srt_text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))

    print(f"\n[OK] Wrote {out_path} ({len(cues)} cues).")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nAborted: interrupted by user.", file=sys.stderr)
        sys.exit(130)
