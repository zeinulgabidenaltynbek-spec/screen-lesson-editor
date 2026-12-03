#!/usr/bin/env python3
"""
Step 4 of screen-lesson-editor:
Per-segment frame-snapped FFmpeg renderer with 15ms audio fades, anullsrc muting
on sped-up segments, and lossless concat demuxer assembly (zero A/V drift).
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    parser.add_argument("--no-loudnorm", action="store_true", help="Skip two-pass EBU R128 loudness normalization")
    parser.add_argument("--target-lufs", type=float, default=None, help="Target integrated loudness in LUFS (default: -16.0)")
    parser.add_argument("--target-tp", type=float, default=None, help="Target true peak in dBTP (default: -1.5)")
    parser.add_argument("--dereverb", action="store_true", help="Apply gentle room-echo and noise-floor reduction before loudnorm")
    parser.add_argument("--deesser", action="store_true", help="Tame harsh sibilance ('s', 'ts' whistling) before loudnorm")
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
    audio_norm = bool(edl.get("audio_norm", True)) and not args.no_loudnorm
    raw_concat = (work_dir / f"{out.stem}_raw_concat.mp4") if audio_norm else out

    subprocess.run([
        ffmpeg, "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-c", "copy",
        "-movflags", "+faststart",
        str(raw_concat),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)

    if audio_norm:
        target_lufs = float(args.target_lufs if args.target_lufs is not None else edl.get("target_lufs", -16.0))
        target_tp = float(args.target_tp if args.target_tp is not None else edl.get("target_tp", -1.5))
        highpass_hz = int(edl.get("highpass_hz", 85))
        dereverb = bool(args.dereverb or edl.get("dereverb", False))
        deesser = bool(args.deesser or edl.get("deesser", False))
        polish_audio_two_pass(ffmpeg, raw_concat, out, target_lufs, target_tp, highpass_hz, dereverb, deesser)
        if not args.keep_temp:
            raw_concat.unlink(missing_ok=True)

    if not args.keep_temp:
        shutil.rmtree(seg_dir, ignore_errors=True)
        list_file.unlink(missing_ok=True)
        if not args.work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)

    print(f"[+] Done: {out}")


def polish_audio_two_pass(
    ffmpeg: str,
    src: Path,
    out: Path,
    target_lufs: float = -16.0,
    target_tp: float = -1.5,
    highpass_hz: int = 85,
    dereverb: bool = False,
    deesser: bool = False,
) -> None:
    """Apply highpass, optional gentle room-EQ/de-esser, and two-pass EBU R128 loudness normalization."""
    pre_filters: List[str] = []
    if highpass_hz > 0:
        pre_filters.append(f"highpass=f={highpass_hz}")
    if dereverb:
        # Cut boxy room resonance (~300 Hz) without gating/compand pumping or denoiser chirps
        pre_filters.append("equalizer=f=300:t=q:w=1.2:g=-2.5")

    base_chain = ",".join(pre_filters)
    base_prefix = f"{base_chain}," if base_chain else ""

    if deesser:
        # Probe raw loudness first so deesser operates at normal speech levels (~ -18 LUFS)
        probe = subprocess.run([
            ffmpeg, "-y", "-i", str(src), "-vn",
            "-af", f"{base_prefix}loudnorm=I={target_lufs}:TP={target_tp}:LRA=11:print_format=json",
            "-f", "null", "-",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True)
        pm = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr, re.DOTALL)
        if pm:
            raw_i = float(json.loads(pm.group(0))["input_i"])
            pre_gain = max(0.0, min(26.0, (target_lufs - 2.0) - raw_i))
            if pre_gain > 1.0:
                pre_filters.append(f"volume={pre_gain:.1f}dB")
        pre_filters.append("deesser=i=0.35:m=0.45:f=0.5:s=o")
        pre_filters.append("highshelf=f=7000:g=-2.5")

    pre_chain = ",".join(pre_filters)
    prefix = f"{pre_chain}," if pre_chain else ""

    print(f"[*] Audio pass 1/2: measuring loudness (target {target_lufs:.1f} LUFS, dereverb={dereverb}, deesser={deesser})...", flush=True)
    pass1 = subprocess.run([
        ffmpeg, "-y", "-i", str(src), "-vn",
        "-af", f"{prefix}loudnorm=I={target_lufs}:TP={target_tp}:LRA=11:print_format=json",
        "-f", "null", "-",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True)

    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", pass1.stderr, re.DOTALL)
    if not m:
        raise RuntimeError(f"Failed to parse loudnorm stats from FFmpeg output:\n{pass1.stderr[-1000:]}")
    stats = json.loads(m.group(0))
    print(
        f"[*] Measured raw audio: I={stats['input_i']} LUFS, TP={stats['input_tp']} dBTP, LRA={stats['input_lra']} LU",
        flush=True,
    )

    ln_pass2 = (
        f"{prefix}loudnorm=I={target_lufs}:TP={target_tp}:LRA=11:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    print("[*] Audio pass 2/2: normalizing with video stream copy...", flush=True)
    subprocess.run([
        ffmpeg, "-y", "-i", str(src),
        "-c:v", "copy",
        "-af", ln_pass2,
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(out),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True)


if __name__ == "__main__":
    main()
