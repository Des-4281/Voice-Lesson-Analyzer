# Voice Lesson Analyzer

Turns one voice lesson recording into a timestamped transcript, the piano pattern, the sung pitch,
vowels and phonation measures, plus draft exercises. See [ARCHITECTURE.md](ARCHITECTURE.md).

> **Status:** v0 code written, not yet run. Next step is installing Python 3.11 and passing `check_env.py`.

## Setup (macOS, Python 3.11 only)

```bash
brew install python@3.11 ffmpeg
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python check_env.py
```

## Run

```bash
export ANTHROPIC_API_KEY=...   # optional; without it, exercise drafts are skipped
python analyze.py path/to/lesson.m4a --teacher Claire
```

Output lands in `cache/<date>-<teacher>/`: `lesson.json`, `report.md`, and each stage's cached files.
Thresholds live in `config.yaml`.
