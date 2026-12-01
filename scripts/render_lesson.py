#!/usr/bin/env python3
"""
Step 4 of screen-lesson-editor:
Per-segment frame-snapped FFmpeg renderer with 15ms audio fades, anullsrc muting
on sped-up segments, and lossless concat demuxer assembly (zero A/V drift).
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def probe_dimensions(video_path: Path) -> Tuple[int, int]:
    res = subprocess.run([
        get_ffprobe(), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", str(video_path),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    stream = json.loads(res.stdout).get("streams", [{}])[0]
    return int(stream.get("width", 0)), int(stream.get("height", 0))


def snap(t: float, fps: int) -> float:
    return round(t * fps) / fps


def render_segment(
    ffmpeg: str,
    src: Path,
    seg_dir: Path,
    idx: int,
    total: int,
    seg: Dict[str, Any],
    fps: int,
    crf: int,
    preset: str,
    fade_sec: float,
    force_even_scale: bool,
) -> Tuple[Path, float]:
    s = snap(float(seg["start"]), fps)
    e = snap(float(seg["end"]), fps)
    speed = float(seg.get("speed", 1.0))
    desc = str(seg.get("comment", ""))
    raw_dur = e - s
    seg_path = seg_dir / f"seg_{idx:03d}.mp4"
    scale_filter = ",scale=trunc(iw/2)*2:trunc(ih/2)*2" if force_even_scale else ""

    if abs(speed - 1.0) < 1e-6:
        dur = raw_dur
        fade_out_st = max(0.0, dur - fade_sec)
        fc = (
            f"[0:v]fps={fps},setpts=PTS-STARTPTS{scale_filter},"
            f"trim=duration={dur:.4f},setpts=PTS-STARTPTS[v];"
            f"[0:a]asetpts=PTS-STARTPTS,afade=t=in:st=0:d={fade_sec:.4f},"
            f"afade=t=out:st={fade_out_st:.4f}:d={fade_sec:.4f},"
            f"apad,atrim=0:{dur:.4f},asetpts=PTS-STARTPTS[a]"
        )
    else:
        dur = snap(raw_dur / speed, fps)
        if dur < 1.0 / fps:
            dur = 1.0 / fps
        fc = (
            f"[0:v]setpts=(PTS-STARTPTS)/{speed},fps={fps}{scale_filter},"
            f"trim=duration={dur:.4f},setpts=PTS-STARTPTS[v];"
            f"anullsrc=channel_layout=stereo:sample_rate=48000:duration={dur:.4f}[a]"
        )

    timescale = fps * 1000
    cmd = [
        ffmpeg, "-y",
        "-ss", f"{s:.4f}",
        "-t", f"{raw_dur:.4f}",
        "-i", str(src),
        "-filter_complex", fc,
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-g", str(fps), "-pix_fmt", "yuv420p", "-video_track_timescale", str(timescale),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        str(seg_path),
    ]

    print(f"[{idx+1:02d}/{total}] {s:7.2f}->{e:7.2f} ({speed:5.1f}x -> {dur:6.2f}s) | {desc}", flush=True)
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg error on segment {idx}:\n{res.stderr}")
    return seg_path, dur


def main() -> None:
    parser = argparse.ArgumentParser(description="Render edited lesson MP4 from an EDL JSON file.")
    parser.add_argument("--input", required=True, help="Path to source video file")
    parser.add_argument("--edl", required=True, help="Path to EDL JSON file")
    parser.add_argument("--output", required=True, help="Path to final output MP4")
    parser.add_argument("--work-dir", default=None, help="Directory for temporary segments (default: alongside output)")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary segment files after concat")
    args = parser.parse_args()

    src = Path(args.input).resolve()
    edl_path = Path(args.edl).resolve()
    out = Path(args.output).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input video not found: {src}")
    if not edl_path.exists():
        raise FileNotFoundError(f"EDL file not found: {edl_path}")

    edl = json.loads(edl_path.read_text(encoding="utf-8-sig"))
    fps = int(edl.get("fps", 30))
    crf = int(edl.get("crf", 18))
    preset = str(edl.get("preset", "medium"))
    fade_sec = float(edl.get("audio_fade_sec", 0.015))
    segments: List[Dict[str, Any]] = edl["segments"]
    if not segments:
        raise ValueError("EDL contains zero segments.")

    prev_end = -1.0
    for i, seg in enumerate(segments):
        s = snap(float(seg["start"]), fps)
        e = snap(float(seg["end"]), fps)
        sp = float(seg.get("speed", 1.0))
        if s < prev_end or e <= s or sp <= 0:
            raise ValueError(f"Invalid or overlapping segment #{i}: start={s}, end={e}, speed={sp}, prev_end={prev_end}")
        prev_end = e

    w, h = probe_dimensions(src)
    force_even = (w % 2 != 0) or (h % 2 != 0)
    if force_even:
        print(f"[*] Odd source dimensions ({w}x{h}), enabling even-dimension scaling for yuv420p.")

    work_dir = Path(args.work_dir).resolve() if args.work_dir else (out.parent / f".tmp_{out.stem}")
    seg_dir = work_dir / "segs"
    seg_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    for old in seg_dir.glob("seg_*.mp4"):
        old.unlink()

    ffmpeg = get_ffmpeg()
    seg_paths: List[Path] = []
    total_dur = 0.0
    for i, seg in enumerate(segments):
        p, dur = render_segment(ffmpeg, src, seg_dir, i, len(segments), seg, fps, crf, preset, fade_sec, force_even)
        seg_paths.append(p)
        total_dur += dur

    list_file = work_dir / "concat_list.txt"
    list_file.write_text("\n".join(f"file '{p.as_posix()}'" for p in seg_paths), encoding="utf-8")

    print(f"[*] Concatenating {len(seg_paths)} segments (expected duration: {total_dur:.2f}s)...", flush=True)
    subprocess.run([
        ffmpeg, "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-c", "copy",
        "-movflags", "+faststart",
        str(out),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)

    if not args.keep_temp:
        shutil.rmtree(seg_dir, ignore_errors=True)
        list_file.unlink(missing_ok=True)
        if not args.work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)

    print(f"[+] Done: {out}")


if __name__ == "__main__":
    main()
