"""Voice Lesson Analyzer v0.

    python analyze.py path/to/lesson.m4a --teacher Claire [--date 2026-12-10] [--no-drafts]

Writes cache/<lesson-id>/lesson.json and report.md. Each stage caches its output in that folder,
so a rerun skips finished stages; delete a stage's file to redo it.
"""
import argparse
import datetime as dt
import json
import re
from pathlib import Path

import yaml

from analyzer import exercises, ingest, notes, report, segment, separate, transcribe, voice
from analyzer.cache import LessonCache

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--date", default=None, help="lesson date YYYY-MM-DD (default: file modified date)")
    ap.add_argument("--config", type=Path, default=HERE / "config.yaml")
    ap.add_argument("--no-drafts", action="store_true", help="skip the Claude exercise drafting call")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    date = args.date or dt.date.fromtimestamp(args.audio.stat().st_mtime).isoformat()
    slug = re.sub(r"[^a-z0-9]+", "-", (args.teacher or args.audio.stem).lower()).strip("-")
    lesson_id = f"{date}-{slug}"
    cache = LessonCache(HERE / cfg["cache_dir"], lesson_id)
    print(f"Lesson {lesson_id} -> {cache.dir}")

    meta = ingest.run(args.audio, cache, cfg["ingest"],
                      {"id": lesson_id, "file": args.audio.name, "teacher": args.teacher, "date": date})
    separate.run(cache, cfg["separate"])
    tr = transcribe.run(cache, cfg["transcribe"])
    segs = segment.run(cache, cfg["segment"], tr, meta["duration_s"])
    nts = notes.run(cache, cfg["notes"], segs)
    vc = voice.run(cache, cfg["voice"], segs, nts)
    drafts = [] if args.no_drafts else exercises.run(cache, cfg["exercises"], meta, segs, tr, nts, vc)

    lesson = report.build_lesson(meta, segs, nts, vc, drafts)
    cache.save("lesson.json", lesson)
    report.write_markdown(lesson, cache.path("report.md"))
    print(json.dumps({"lesson_json": str(cache.path("lesson.json")), "report": str(cache.path("report.md"))}, indent=2))


if __name__ == "__main__":
    main()
