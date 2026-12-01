#!/usr/bin/env python3
"""
Step 1 of screen-lesson-editor:
Probe input video, extract 16kHz mono WAV, detect silence intervals,
run CPU INT8 faster-whisper transcription, and extract preview contact sheets.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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


def get_ffprobe() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe not found in PATH. Install FFmpeg with ffprobe.")
    return exe


def format_ts(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:05.2f}"
    return f"{mins:02d}:{secs:05.2f}"


def probe_video(video_path: Path) -> Dict[str, Any]:
    cmd = [
        get_ffprobe(),
        "-v", "error",
        "-show_entries", "format=duration,size,bit_rate",
        "-show_entries", "stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,duration,sample_rate,channels",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    data = json.loads(res.stdout)
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    fmt = data.get("format", {})

    fps_raw = v_stream.get("r_frame_rate", "30/1")
    num, _, den = fps_raw.partition("/")
    fps = float(num) / float(den) if den and float(den) != 0 else 30.0

    return {
        "file": str(video_path),
        "duration": float(fmt.get("duration") or v_stream.get("duration") or 0.0),
        "size_bytes": int(fmt.get("size") or 0),
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "fps": round(fps, 3),
        "video_codec": v_stream.get("codec_name"),
        "audio_codec": a_stream.get("codec_name"),
        "sample_rate": int(a_stream.get("sample_rate") or 48000),
        "channels": int(a_stream.get("channels") or 2),
    }


def extract_wav(video_path: Path, wav_path: Path) -> None:
    cmd = [
        get_ffmpeg(), "-y",
        "-i", str(video_path),
        "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    print(f"[*] Extracting 16kHz mono WAV -> {wav_path.name}...", flush=True)
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)


def detect_silence(video_path: Path, noise_db: float, min_dur: float) -> List[Dict[str, float]]:
    cmd = [
        get_ffmpeg(), "-hide_banner",
        "-i", str(video_path),
        "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}",
        "-f", "null", "-",
    ]
    print(f"[*] Running silencedetect (noise={noise_db}dB, d={min_dur}s)...", flush=True)
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    text = res.stderr.decode("utf-8", errors="replace")

    intervals = []
    for end_str, dur_str in re.findall(
        r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", text
    ):
        end = float(end_str)
        dur = float(dur_str)
        start = max(0.0, end - dur)
        intervals.append({"start": round(start, 3), "end": round(end, 3), "duration": round(dur, 3)})
    return intervals


def run_whisper(wav_path: Path, model_name: str, language: Optional[str], threads: int) -> Dict[str, Any]:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    from faster_whisper import WhisperModel

    local_cache = Path.home() / ".cache" / "whisper_models" / model_name
    model_ref = str(local_cache) if local_cache.is_dir() else model_name
    print(f"[*] Loading faster-whisper '{model_ref}' (CPU INT8, threads={threads})...", flush=True)
    model = WhisperModel(model_ref, device="cpu", compute_type="int8", cpu_threads=threads)

    t0 = time.time()
    lang_arg = None if (language is None or language.lower() == "auto") else language
    segments_raw, info = model.transcribe(
        str(wav_path),
        language=lang_arg,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    segments = []
    for s in segments_raw:
        txt = s.text.strip()
        if txt:
            segments.append({
                "start": round(float(s.start), 2),
                "end": round(float(s.end), 2),
                "text": txt,
            })

    elapsed = time.time() - t0
    print(f"[*] Transcription finished in {elapsed:.1f}s ({len(segments)} segments).", flush=True)
    return {
        "model": model_name,
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "duration": round(float(info.duration), 2),
        "segments": segments,
    }


def render_contact_sheets(
    video_path: Path,
    grids_dir: Path,
    duration: float,
    silences: List[Dict[str, float]],
    target_wait_sec: float = 6.5,
) -> List[str]:
    grids_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg()
    generated: List[str] = []

    # 1. Overview contact sheet of the entire video (~25-30 frames on 5x6)
    step = max(2.0, duration / 28.0)
    overview_path = grids_dir / "overview.jpg"
    subprocess.run([
        ffmpeg, "-y", "-i", str(video_path),
        "-vf", f"fps=1/{step:.2f},scale=360:-1,drawtext=text='%{{pts\\:hms}}':x=5:y=5:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.7,tile=5x6",
        str(overview_path),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    generated.append(str(overview_path))

    # 2. Dedicated sheets for every long silence / AI wait >= 10s
    long_gaps = [g for g in silences if g["duration"] >= 10.0]
    for idx, g in enumerate(long_gaps):
        ss = max(0.0, g["start"] - 2.0)
        to = min(duration, g["end"] + 2.0)
        span = to - ss
        gap_step = max(2.0, span / 18.0)
        out_pattern = grids_dir / f"gap_{idx+1:02d}_{int(g['start'])}s_to_{int(g['end'])}s_%02d.jpg"
        subprocess.run([
            ffmpeg, "-y", "-ss", f"{ss:.2f}", "-to", f"{to:.2f}",
            "-i", str(video_path),
            "-vf", f"fps=1/{gap_step:.2f},scale=360:-1,drawtext=text='%{{pts\\:hms}}':x=5:y=5:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.7,tile=4x5",
            str(out_pattern),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        for p in sorted(grids_dir.glob(f"gap_{idx+1:02d}_*.jpg")):
            generated.append(str(p))

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a raw lesson/screencast for editing.")
    parser.add_argument("--input", required=True, help="Path to source video file")
    parser.add_argument("--work-dir", required=True, help="Directory for analysis outputs")
    parser.add_argument("--model", default="large-v3-turbo", help="faster-whisper model (default: large-v3-turbo)")
    parser.add_argument("--language", default="ru", help="Language code or 'auto' (default: ru)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for Whisper (default: 4)")
    parser.add_argument("--silence-db", type=float, default=-42.0, help="Silence threshold in dB (default: -42)")
    parser.add_argument("--min-silence", type=float, default=0.45, help="Min silence duration in sec (default: 0.45)")
    parser.add_argument("--target-wait", type=float, default=6.5, help="Target sec for sped-up AI wait blocks (default: 6.5)")
    parser.add_argument("--skip-whisper", action="store_true", help="Skip Whisper transcription")
    parser.add_argument("--no-grids", action="store_true", help="Skip contact sheet generation")
    args = parser.parse_args()

    video_path = Path(args.input).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    probe = probe_video(video_path)
    (work_dir / "probe.json").write_text(json.dumps(probe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[*] Source: {video_path.name} | {probe['width']}x{probe['height']} @ {probe['fps']}fps | {format_ts(probe['duration'])} ({probe['duration']:.2f}s)")

    wav_path = work_dir / "audio_16k.wav"
    extract_wav(video_path, wav_path)

    silences = detect_silence(video_path, args.silence_db, args.min_silence)
    (work_dir / "silence.json").write_text(json.dumps(silences, ensure_ascii=False, indent=2), encoding="utf-8")

    total_silence = sum(s["duration"] for s in silences)
    print(f"[*] Silence intervals (>= {args.min_silence}s @ {args.silence_db}dB): {len(silences)}, total={total_silence:.1f}s")

    summary_lines = [
        f"Source: {video_path}",
        f"Resolution: {probe['width']}x{probe['height']} @ {probe['fps']} fps | Duration: {format_ts(probe['duration'])} ({probe['duration']:.2f}s)",
        f"Total silence ({args.silence_db}dB, >= {args.min_silence}s): {total_silence:.1f}s across {len(silences)} intervals",
        "",
        "=== SILENCE INTERVALS >= 1.2s (with suggested speed for >=15s blocks) ===",
    ]
    for s in silences:
        if s["duration"] >= 1.2:
            hint = ""
            if s["duration"] >= 15.0:
                rec_speed = round(s["duration"] / args.target_wait, 1)
                hint = f"  --> suggest {rec_speed}x (~{args.target_wait:.1f}s)"
            summary_lines.append(
                f"  {s['start']:8.2f} -> {s['end']:8.2f} ({s['duration']:7.2f}s) | {format_ts(s['start'])} -> {format_ts(s['end'])}{hint}"
            )

    if not args.skip_whisper:
        tr = run_whisper(wav_path, args.model, args.language, args.threads)
        (work_dir / "transcript.json").write_text(json.dumps(tr, ensure_ascii=False, indent=2), encoding="utf-8")

        txt_lines = [
            f"# Transcript: {video_path.name}",
            f"# Duration: {format_ts(probe['duration'])} ({probe['duration']:.1f}s) | Model: {args.model} | Lang: {tr['language']} ({tr['language_probability']:.1%})",
            "-" * 60,
        ]
        for idx, seg in enumerate(tr["segments"]):
            txt_lines.append(
                f"{idx:3d} [{seg['start']:7.2f} - {seg['end']:7.2f}] ({format_ts(seg['start'])} - {format_ts(seg['end'])}) | {seg['text']}"
            )
        (work_dir / "transcript.txt").write_text("\n".join(txt_lines), encoding="utf-8")

    if not args.no_grids:
        print("[*] Generating preview contact sheets...", flush=True)
        grids = render_contact_sheets(video_path, work_dir / "grids", probe["duration"], silences, args.target_wait)
        summary_lines.append("")
        summary_lines.append("=== CONTACT SHEETS ===")
        summary_lines.extend(f"  {g}" for g in grids)

    (work_dir / "analysis_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"[+] Analysis complete in: {work_dir}")


if __name__ == "__main__":
    main()
