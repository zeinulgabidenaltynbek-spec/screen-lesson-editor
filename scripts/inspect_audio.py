#!/usr/bin/env python3
"""
Step 2 helper of screen-lesson-editor:
Print RMS dBFS audio envelope and optional word-level Whisper timestamps
for specific cut-point time ranges (e.g. --ranges "205-225,1452-1473").
"""

import argparse
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import List, Tuple

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def get_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def parse_ranges(spec: str) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        t0, t1 = float(a), float(b)
        if t1 <= t0:
            raise ValueError(f"Invalid range '{part}': end must be > start")
        out.append((t0, t1))
    return out


def print_envelope(samples: Tuple[int, ...], sr: int, t0: float, t1: float, step: float) -> None:
    print(f"=== Audio Envelope {t0:.2f}s - {t1:.2f}s (step={step}s) ===")
    total_sec = len(samples) / sr
    t = max(0.0, t0)
    end = min(total_sec, t1)
    while t < end:
        i0 = int(t * sr)
        i1 = min(len(samples), int((t + step) * sr))
        chunk = samples[i0:i1]
        if not chunk:
            break
        rms = math.sqrt(sum(x * x for x in chunk) / len(chunk))
        db = 20.0 * math.log10(max(rms, 1.0) / 32768.0)
        bar = "#" * max(0, int((db + 60.0) / 2.0))
        print(f"  {t:7.2f}: {db:5.1f} dB {bar}")
        t += step


def print_word_timestamps(
    wav_path: Path, ranges: List[Tuple[float, float]], model_name: str, language: str, threads: int
) -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    from faster_whisper import WhisperModel

    local_cache = Path.home() / ".cache" / "whisper_models" / model_name
    model_ref = str(local_cache) if local_cache.is_dir() else model_name
    model = WhisperModel(model_ref, device="cpu", compute_type="int8", cpu_threads=threads)
    ffmpeg = get_ffmpeg()
    lang_arg = None if language.lower() == "auto" else language

    with tempfile.TemporaryDirectory() as tmp:
        for idx, (t0, t1) in enumerate(ranges):
            sub_wav = Path(tmp) / f"slice_{idx}.wav"
            subprocess.run([
                ffmpeg, "-y", "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}",
                "-i", str(wav_path), "-c", "copy", str(sub_wav),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            segs, _ = model.transcribe(str(sub_wav), language=lang_arg, beam_size=5, word_timestamps=True, vad_filter=False)
            print(f"=== Word Timestamps {t0:.2f}s - {t1:.2f}s ===")
            for s in segs:
                words = " ".join(f"{w.word.strip()}[{t0+w.start:.2f}-{t0+w.end:.2f}]" for w in (s.words or []))
                print(f"  [{t0+s.start:7.2f}-{t0+s.end:7.2f}] {words}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect RMS audio envelope and word timestamps on specific ranges.")
    parser.add_argument("--wav", required=True, help="Path to 16kHz mono WAV (e.g. from analyze_lesson.py)")
    parser.add_argument("--ranges", required=True, help="Comma-separated start-end pairs in seconds, e.g. '205-225,1452-1473'")
    parser.add_argument("--step", type=float, default=0.2, help="Envelope step in seconds (default: 0.2)")
    parser.add_argument("--words", action="store_true", help="Also run word-level Whisper on these ranges")
    parser.add_argument("--model", default="large-v3-turbo", help="Whisper model for --words (default: large-v3-turbo)")
    parser.add_argument("--language", default="ru", help="Language code or 'auto' (default: ru)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4)")
    args = parser.parse_args()

    wav_path = Path(args.wav).resolve()
    if not wav_path.exists():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    ranges = parse_ranges(args.ranges)
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)

    for t0, t1 in ranges:
        print_envelope(samples, sr, t0, t1, args.step)

    if args.words:
        print_word_timestamps(wav_path, ranges, args.model, args.language, args.threads)


if __name__ == "__main__":
    main()
