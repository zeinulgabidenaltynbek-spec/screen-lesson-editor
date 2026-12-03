---
name: screen-lesson-editor
description: End-to-end workflow and scripts for editing raw single-take screen-recording lessons, tutorials, and screencasts. Automatically removes failed takes, stumbles, long silences, and sensitive screens while speeding up long waiting/generation blocks to 5-8 seconds with muted audio, frame-snapped cuts, zero A/V drift, and post-render verification.
---

# Screen Lesson Editor

Use this skill whenever the user wants to edit raw screen-recording lessons or tutorials recorded in a single continuous take (instead of re-recording after every stumble or waiting in silence while AI tools generate results).

## Core Principles

1. **Never trust Whisper timestamps alone.**
   `faster-whisper` frequently hallucinates phrases inside long silences or pulls segment end timestamps into trailing quiet sections. Always cross-check `transcript.json`, FFmpeg `silencedetect` (`-42 dB`), and raw RMS dBFS envelopes (`inspect_audio.py`) before finalizing any cut point.
2. **Inspect visual contact sheets before cutting.**
   Silence does not automatically mean an empty screen or failed take. A quiet block might be an AI generation wait (speed up), a silent video/result demo playback (keep at `1.0x`), a broken take/retake (cut), or an accidental reveal of a password manager, API key, or private tab (cut). Always inspect `grids/overview.jpg` and `grids/gap_*.jpg` with `read_file`.
3. **Cap sped-up waits at 5-8 seconds with muted audio.**
   Long waiting or generation blocks (`>= 10s` of inactivity) should be compressed so the viewer waits at most `5-8s` (`speed = raw_dur / target_sec`, default target `6.5s`). Always mute audio on `speed > 1.0` segments using `anullsrc` - never feed high-speed speech or clicks through `atempo`.
4. **Frame-snapped, segment-by-segment rendering.**
   Snap every `start` and `end` to the target FPS grid (`fps = 30` by default). Render each EDL segment individually with a `15ms` (`0.015s`) audio fade-in/fade-out on `1.0x` segments, force even dimensions, set `video_track_timescale = fps * 1000`, and concatenate via FFmpeg concat demuxer (`-c copy -movflags +faststart`). This prevents `split=N` RAM spikes and A/V sync drift.
5. **CPU INT8 inference only (unless GPU is explicitly configured).**
   Run `faster-whisper` with `device="cpu"`, `compute_type="int8"`, and `--threads 4` by default so transcription works reliably on laptops without CUDA.
6. **Normalize loudness and clean up room acoustics.**
   Raw screen recordings are often recorded too quietly (`-35` to `-45 LUFS`) or with room echo. `render_lesson.py` automatically runs a post-concat `highpass=f=85` + two-pass EBU R128 `loudnorm` to `-16.0 LUFS` / `-1.5 dBTP` (with `-c:v copy`). Pass `--dereverb` (or `"dereverb": true` in `edl.json`) when the raw mic has noticeable room echo or background hiss, and `--deesser` (or `"deesser": true`) when boosting quiet mics makes "s"/"ts" sibilants whistle.
7. **Verify and clean up.**
   Every rendered lesson must pass `verify_lesson.py` (`|video_dur - audio_dur| <= 0.10s` and `integrated_lufs` in `-20..-13 LUFS`) and a visual check of `final_check.jpg`. Delete temporary `.wav` and per-segment temp clips before finishing. Keep private user paths, credentials, and raw lesson files out of public artifacts.

## Workflow (5 Steps)

Resolve script paths relative to this skill folder (`scripts/`).

### Step 1: Analyze the Raw Lesson

Run `analyze_lesson.py` to probe stream metadata, extract 16 kHz mono WAV, detect silences, run CPU INT8 Whisper transcription, and generate contact sheets:

```bash
python scripts/analyze_lesson.py \
  --input "<raw_lesson.mp4>" \
  --work-dir "<work_dir>" \
  --model large-v3-turbo \
  --language ru \
  --threads 4 \
  --silence-db -42.0 \
  --min-silence 0.45 \
  --target-wait 6.5
```

Useful flags:
- `--skip-whisper` to reuse or skip transcription during quick re-runs.
- `--no-grids` to skip contact sheet generation.

Outputs created in `<work_dir>`:
- `probe.json` - video/audio stream metadata, FPS, resolution, duration.
- `silence.json` - FFmpeg `silencedetect` intervals.
- `transcript.txt` and `transcript.json` - timestamped segments.
- `analysis_summary.txt` - human-readable summary with suggested speeds for long gaps.
- `audio_16k.wav` - mono 16 kHz audio for exact envelope inspection.
- `grids/overview.jpg` and `grids/gap_XX_<start>s_to_<end>s_01.jpg` - contact sheets for visual inspection.

### Step 2: Inspect Visuals and Exact Audio Boundaries

1. Open `<work_dir>/analysis_summary.txt`, `<work_dir>/transcript.txt`, `<work_dir>/grids/overview.jpg`, and each `<work_dir>/grids/gap_*.jpg` using `read_file`.
2. For any ambiguous cut boundary (stumbles, retakes, trailing coughs, or suspected Whisper hallucination), run `inspect_audio.py` to inspect the 0.2s RMS dBFS envelope and optional word-level timestamps:

```bash
python scripts/inspect_audio.py \
  --wav "<work_dir>/audio_16k.wav" \
  --ranges "205-225,1452-1473" \
  --step 0.2 \
  --words \
  --model large-v3-turbo \
  --language ru \
  --threads 4
```

Decide for every block whether to:
- **Keep (`speed: 1.0`)** - normal speech or silent playback/demo that the viewer needs to watch in real time.
- **Speed up (`speed > 1.0`)** - loading, rendering, or AI generation waits (`speed = raw_dur / 6.5`, keeping final segment duration within `5-8s`).
- **Cut (omit from EDL)** - failed takes, restarts, long dead pauses, off-topic interruptions, or sensitive screens (passwords, tokens, private chats).

### Step 3: Build the EDL JSON

Create `<work_dir>/edl.json` following `examples/example_edl.json`:

```json
{
  "fps": 30,
  "crf": 18,
  "preset": "medium",
  "audio_fade_sec": 0.015,
  "segments": [
    {
      "start": 4.2,
      "end": 185.6,
      "speed": 1.0,
      "comment": "Intro and main walkthrough"
    },
    {
      "start": 192.4,
      "end": 238.0,
      "speed": 7.0,
      "comment": "AI generation wait compressed to ~6.5s"
    }
  ]
}
```

Checklist before rendering:
- Ensure segments are strictly chronological and non-overlapping.
- Double-check that every `speed > 1.0` segment lands within `5-8s` (`(end - start) / speed`).
- Double-check cut boundaries against `inspect_audio.py` so no spoken syllable is clipped.

### Step 4: Render the Final Video

Run `render_lesson.py`:

```bash
python scripts/render_lesson.py \
  --input "<raw_lesson.mp4>" \
  --edl "<work_dir>/edl.json" \
  --output "<final_lesson.mp4>" \
  --work-dir "<work_dir>"
```

Pass `--dereverb` if the raw mic has room echo/reverb, `--deesser` to tame harsh sibilants, `--no-loudnorm` to skip loudness normalization, or `--keep-temp` only if you need to debug individual rendered segment files.

### Step 5: Verify Output and Clean Up

Run `verify_lesson.py`:

```bash
python scripts/verify_lesson.py \
  --input "<final_lesson.mp4>" \
  --out-dir "<work_dir>/verify" \
  --transcribe \
  --model small \
  --language ru \
  --threads 4
```

Verification checklist:
1. Check `verify_probe.json` (and stdout) to confirm `sync_ok: true` (`|video_dur - audio_dur| <= 0.10s`) and `loudness_ok: true` (`integrated_lufs` around `-16.0 LUFS`, `true_peak_dbtp <= -0.8`).
2. Inspect `<work_dir>/verify/final_check.jpg` to ensure clean transitions, proper framing, and zero black frames or leaked secrets.
3. Skim `<stem>_transcript.txt` (if `--transcribe` was enabled) to confirm smooth flow and no duplicated takes.
4. Remove large temporary files (`audio_16k.wav`, temporary segment directories) once verified.
