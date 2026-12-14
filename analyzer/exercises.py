"""Stage 8, exercise drafts: one Claude API call per singing segment (key from ANTHROPIC_API_KEY).

Claude sees the 60 s of transcript before the segment plus the measured pattern, key, vowel and
measures, and returns one draft in the Notion exercise format. Drafts stay status "draft" until approved.
"""
import json
import os
import re

from .cache import log

OUT = "exercise_drafts.json"

PROMPT = """You are helping a voice student log exercises from a lesson with their teacher {teacher}.

Here is what was said in the {context_s} seconds before the exercise (no speaker labels):
<transcript>
{transcript}
</transcript>

Here is what the analysis tools measured for the exercise itself (segment {seg_id}, {start}-{end} s):
<measurements>
{measurements}
</measurements>

Write one draft exercise entry. Use only what the transcript and measurements support; if the teacher
did not give a cue, leave cues empty rather than inventing one. Name the vowel in plain words ("ah", "oo").
Reply with only a JSON object with these keys:
  "name": short descriptive name,
  "pattern": scale degrees joined by "-" (e.g. "1-3-5-8-5-3-1"),
  "key": starting key and how it moves (e.g. "C major, up by half steps"),
  "vowel": the vowel or syllable sung,
  "cues": list of the teacher's cues, quoted or closely paraphrased from the transcript
"""


def _measurements(seg_id, notes, voice):
    n = notes[seg_id]
    sung = [{**s, **v} for s, v in zip(n["sung_notes"], voice.get(seg_id, []))]
    return json.dumps({"pattern": n["pattern"], "pitch_method": n["pitch_method"], "sung_notes": sung}, indent=1)


def _parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:200]}")
    return json.loads(m.group(0))


def run(cache, cfg, meta, segments, transcript, notes, voice):
    if cache.has(OUT):
        log("exercises", "cached, skipping")
        return cache.load(OUT)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        log("exercises", "ANTHROPIC_API_KEY not set, skipping drafts")
        return []
    import anthropic
    client = anthropic.Anthropic()
    drafts = []
    for seg in segments:
        if seg["id"] not in notes:
            continue
        ctx = " ".join(w["word"] for w in transcript["words"]
                       if seg["start"] - cfg["context_s"] <= w["start"] < seg["start"])
        prompt = PROMPT.format(teacher=meta.get("teacher") or "(unknown)", context_s=cfg["context_s"],
                               transcript=ctx or "(nothing said)", seg_id=seg["id"],
                               start=seg["start"], end=seg["end"],
                               measurements=_measurements(seg["id"], notes, voice))
        msg = client.messages.create(model=cfg["model"], max_tokens=cfg["max_tokens"],
                                     messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in msg.content if b.type == "text")
        try:
            d = _parse(text)
        except (ValueError, json.JSONDecodeError) as e:
            log("exercises", f"{seg['id']}: could not parse reply ({e})")
            continue
        drafts.append({"segment": seg["id"], "name": d.get("name", ""), "pattern": d.get("pattern", ""),
                       "key": d.get("key", ""), "vowel": d.get("vowel", ""), "cues": d.get("cues", []),
                       "status": "draft"})
        log("exercises", f"{seg['id']}: {drafts[-1]['name']}")
    cache.save(OUT, drafts)
    return drafts
