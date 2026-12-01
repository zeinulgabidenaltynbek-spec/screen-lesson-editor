# Screen Lesson Editor

An Antigravity skill and Python/FFmpeg toolkit for turning raw, single-take screen-recording lessons into clean, tight final videos - without re-recording takes or spending hours scrubbing timelines manually.

## Why It Exists

Recording educational screencasts usually forces an annoying choice: stop and re-record every time you stumble or wait for a tool to finish generating, or spend hours manually cutting dead air in a video editor.

`screen-lesson-editor` lets you record everything in one continuous take, then runs an automated analysis + EDL rendering pipeline:
- Detects silences and transcribes speech locally on CPU (`faster-whisper` INT8, no CUDA required).
- Generates visual contact sheets (`overview.jpg` and per-gap `gap_*.jpg`) so you never cut real silent demos or accidentally leak passwords/secrets.
- Inspects exact 0.2s RMS dBFS envelopes and word timestamps to avoid Whisper timestamp hallucinations.
- Compresses long waiting/generation blocks to `5-8s` with muted audio (`anullsrc`).
- Renders frame-snapped EDL segments with `15ms` audio fades, even-dimension scaling, and `video_track_timescale` protection against A/V drift.
- Verifies final stream synchronization (`<= 0.10s` drift) and outputs a post-render contact sheet and optional transcript.

## Prerequisites

- **Python 3.10+**
- **FFmpeg & FFprobe** installed and available in `PATH`
- Python packages from `requirements.txt`:
  - `faster-whisper>=1.0.0`
  - `imageio-ffmpeg>=0.4.9`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Installation as an Antigravity Skill

Install globally so the skill is available in every workspace and chat:

```bash
git clone https://github.com/zeinulgabidenaltynbek-spec/screen-lesson-editor.git ~/.gemini/config/skills/screen-lesson-editor
```

Or on Windows PowerShell:

```powershell
git clone https://github.com/zeinulgabidenaltynbek-spec/screen-lesson-editor.git "$env:USERPROFILE\.gemini\config\skills\screen-lesson-editor"
```

## Quickstart CLI

1. **Analyze the raw screen recording:**

```bash
python scripts/analyze_lesson.py \
  --input lesson_raw.mp4 \
  --work-dir ./work \
  --model large-v3-turbo \
  --language ru \
  --threads 4 \
  --silence-db -42.0 \
  --min-silence 0.45 \
  --target-wait 6.5
```

2. **Inspect ambiguous audio ranges (RMS dBFS + optional word timestamps):**

```bash
python scripts/inspect_audio.py \
  --wav ./work/audio_16k.wav \
  --ranges "205-225,1452-1473" \
  --step 0.2 \
  --words \
  --model large-v3-turbo \
  --language ru \
  --threads 4
```

3. **Create an EDL JSON file** (see [`examples/example_edl.json`](examples/example_edl.json)):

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
      "comment": "Intro and core explanation"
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

4. **Render the final video:**

```bash
python scripts/render_lesson.py \
  --input lesson_raw.mp4 \
  --edl ./work/edl.json \
  --output lesson_edited.mp4 \
  --work-dir ./work
```

5. **Verify A/V sync, visual grid, and optional final transcript:**

```bash
python scripts/verify_lesson.py \
  --input lesson_edited.mp4 \
  --out-dir ./work/verify \
  --transcribe \
  --model small \
  --language ru \
  --threads 4
```

## Repository Structure

- [`SKILL.md`](SKILL.md) - Antigravity skill instructions and 5-step editing protocol.
- [`scripts/analyze_lesson.py`](scripts/analyze_lesson.py) - FFprobe, silence detection, CPU INT8 Whisper transcription, and contact sheet generator.
- [`scripts/inspect_audio.py`](scripts/inspect_audio.py) - 0.2s RMS dBFS envelope and word-level boundary inspector.
- [`scripts/render_lesson.py`](scripts/render_lesson.py) - Frame-snapped EDL renderer with audio fades and `anullsrc` muting for sped-up blocks.
- [`scripts/verify_lesson.py`](scripts/verify_lesson.py) - Post-render A/V sync check, contact sheet, and optional transcription sanity check.
- [`examples/example_edl.json`](examples/example_edl.json) - Sample EDL schema.
- [`requirements.txt`](requirements.txt) - Python dependencies.

## License

[MIT](LICENSE)
