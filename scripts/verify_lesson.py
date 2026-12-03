#!/usr/bin/env python3
"""
Step 5 of screen-lesson-editor:
Verify rendered MP4 via ffprobe (A/V duration drift check), render a full
overview contact sheet, and optionally run a sanity-check Whisper transcript.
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
from typing import Dict, Optional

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
        raise RuntimeError("ffprobe not found in PATH.")
    return exe


def format_ts(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:05.2f}"
    return f"{mins:02d}:{secs:05.2f}"


def check_streams(video_path: Path) -> dict:
    res = subprocess.run([
        get_ffprobe(), "-v", "error",
        "-show_entries", "format=duration,size,bit_rate",
        "-show_entries", "stream=index,codec_type,codec_name,width,height,r_frame_rate,duration",
        "-of", "json", str(video_path),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    data = json.loads(res.stdout)
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    fmt = data.get("format", {})

    v_dur = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
    a_dur = float(a_stream.get("duration") or fmt.get("duration") or 0.0)
    drift = abs(v_dur - a_dur)

    info = {
        "file": str(video_path),
        "size_mb": round(int(fmt.get("size") or 0) / (1024 * 1024), 2),
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "r_frame_rate": v_stream.get("r_frame_rate"),
        "video_duration": round(v_dur, 4),
        "audio_duration": round(a_dur, 4),
        "av_drift_sec": round(drift, 4),
        "sync_ok": drift <= 0.10,
    }
    print(
        f"[*] Verified streams: {info['width']}x{info['height']} @ {info['r_frame_rate']} | "
        f"size={info['size_mb']} MB | v_dur={v_dur:.3f}s | a_dur={a_dur:.3f}s | drift={drift:.4f}s"
    )
    if not info["sync_ok"]:
        print(f"[!] WARNING: A/V drift {drift:.3f}s exceeds 0.10s threshold!", file=sys.stderr)
    return info


def check_loudness(video_path: Path) -> Dict[str, object]:
    """Measure integrated LUFS, true peak dBTP, and LRA via FFmpeg loudnorm."""
    res = subprocess.run([
        get_ffmpeg(), "-y", "-i", str(video_path), "-vn",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, re.DOTALL)
    if not m:
        return {"loudness_ok": False, "error": "Could not parse loudnorm output"}
    stats = json.loads(m.group(0))
    lufs = float(stats["input_i"])
    tp = float(stats["input_tp"])
    lra = float(stats["input_lra"])
    loudness_ok = (-20.0 <= lufs <= -13.0) and (tp <= -0.8)
    print(f"[*] Verified audio: I={lufs:.2f} LUFS | TP={tp:.2f} dBTP | LRA={lra:.2f} LU | ok={loudness_ok}")
    if not loudness_ok:
        print(
            f"[!] WARNING: Audio loudness out of target range (-16 LUFS / <= -1.5 dBTP): I={lufs:.2f}, TP={tp:.2f}",
            file=sys.stderr,
        )
    return {
        "integrated_lufs": round(lufs, 2),
        "true_peak_dbtp": round(tp, 2),
        "lra_lu": round(lra, 2),
        "loudness_ok": loudness_ok,
    }


def render_final_sheet(video_path: Path, duration: float, out_jpg: Path) -> None:
    step = max(2.0, duration / 28.0)
    subprocess.run([
        get_ffmpeg(), "-y", "-i", str(video_path),
        "-vf", f"fps=1/{step:.2f},scale=380:-1,drawtext=text='%{{pts\\:hms}}':x=5:y=5:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.7,tile=5x6",
        str(out_jpg),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    print(f"[+] Final contact sheet saved: {out_jpg}")


def run_sanity_transcript(video_path: Path, out_dir: Path, model_name: str, language: Optional[str], threads: int) -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    from faster_whisper import WhisperModel

    wav_path = out_dir / f"{video_path.stem}_verify_16k.wav"
    subprocess.run([
        get_ffmpeg(), "-y", "-i", str(video_path),
        "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)

    try:
        local_cache = Path.home() / ".cache" / "whisper_models" / model_name
        model_ref = str(local_cache) if local_cache.is_dir() else model_name
        print(f"[*] Running verification transcript ({model_ref}, CPU INT8)...", flush=True)
        model = WhisperModel(model_ref, device="cpu", compute_type="int8", cpu_threads=threads)
        lang_arg = None if (language is None or language.lower() == "auto") else language
        t0 = time.time()
        segs_raw, info = model.transcribe(str(wav_path), language=lang_arg, beam_size=5, vad_filter=True, vad_parameters={"min_silence_duration_ms": 500})
        segs = [{"start": round(float(s.start), 2), "end": round(float(s.end), 2), "text": s.text.strip()} for s in segs_raw if s.text.strip()]
        print(f"[*] Verification transcription done in {time.time() - t0:.1f}s ({len(segs)} segments).")

        txt_path = out_dir / f"{video_path.stem}_transcript.txt"
        json_path = out_dir / f"{video_path.stem}_transcript.json"
        lines = [
            f"# Transcript: {video_path.name}",
            f"# Duration: {format_ts(info.duration)} ({info.duration:.1f}s) | Model: {model_name}",
            "-" * 60,
        ]
        for s in segs:
            lines.append(f"[{format_ts(s['start'])} - {format_ts(s['end'])}] {s['text']}")
        txt_path.write_text("\n".join(lines), encoding="utf-8")
        json_path.write_text(json.dumps({"source": video_path.name, "duration": info.duration, "model": model_name, "segments": segs}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[+] Transcript saved: {txt_path}")
    finally:
        wav_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify final edited lesson MP4.")
    parser.add_argument("--input", required=True, help="Path to rendered MP4 file")
    parser.add_argument("--out-dir", required=True, help="Directory for verification sheet and optional transcript")
    parser.add_argument("--transcribe", action="store_true", help="Run verification Whisper transcript on final MP4")
    parser.add_argument("--model", default="small", help="Whisper model for --transcribe (default: small)")
    parser.add_argument("--language", default="ru", help="Language code or 'auto' (default: ru)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for Whisper (default: 4)")
    args = parser.parse_args()

    video_path = Path(args.input).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    info = check_streams(video_path)
    info.update(check_loudness(video_path))
    (out_dir / "verify_probe.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    render_final_sheet(video_path, info["video_duration"], out_dir / "final_check.jpg")

    if args.transcribe:
        run_sanity_transcript(video_path, out_dir, args.model, args.language, args.threads)


if __name__ == "__main__":
    main()
