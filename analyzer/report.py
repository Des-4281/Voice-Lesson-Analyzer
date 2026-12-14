"""Stage 9, report: assemble lesson.json and write report.md. Every value is copied from a stage's output."""
from .cache import log


def ts(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _fmt(v, nd=0):
    if v is None:
        return "–"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def build_lesson(meta, segments, notes, voice, drafts):
    out_segments = []
    for seg in segments:
        s = dict(seg)
        if seg["id"] in notes:
            n = notes[seg["id"]]
            s["piano_notes"] = n["piano_notes"]
            s["pattern"] = n["pattern"]
            s["pitch_method"] = n["pitch_method"]
            s["sung_notes"] = [{**sn, **vm} for sn, vm in zip(n["sung_notes"], voice.get(seg["id"], []))] \
                if seg["id"] in voice else n["sung_notes"]
        out_segments.append(s)
    return {"lesson": meta, "segments": out_segments, "exercise_drafts": drafts}


def write_markdown(lesson, path):
    m = lesson["lesson"]
    lines = [f"# Lesson {m['id']}", "",
             f"Teacher: {m.get('teacher') or '–'} · Date: {m.get('date')} · File: {m['file']} · "
             f"Length: {ts(m['duration_s'])}", ""]
    drafts = {d["segment"]: d for d in lesson["exercise_drafts"]}
    for seg in lesson["segments"]:
        head = f"## [{ts(seg['start'])}–{ts(seg['end'])}] {seg['kind']} ({seg['id']})"
        if seg["kind"] == "speech":
            lines += [head, "", seg.get("text") or "_(no words aligned)_", ""]
        elif seg["kind"] == "singing":
            p = seg.get("pattern")
            lines += [head, ""]
            if p:
                lines.append(f"Pattern: {'-'.join(p['degrees'])} · start {p['start_note']} · "
                             f"step {p['step'] or '–'} · range {p['range']}")
            else:
                lines.append("Pattern: no piano notes detected")
            lines += ["", "| Time | Sung Hz | Target | Cents off | Phones | F1 | F2 | HNR dB | CPP dB | H1–H2 | Jitter % | Shimmer % |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for n in seg.get("sung_notes", []):
                low = " *" if n.get("formant_confidence") == "low" else ""
                lines.append(
                    f"| {ts(n['start'])} | {_fmt(n['median_hz'], 1)} | {n.get('target') or '–'} | "
                    f"{_fmt(n.get('cents_off'))} | {n.get('phones') or '–'} | {_fmt(n.get('f1_hz'))}{low} | "
                    f"{_fmt(n.get('f2_hz'))}{low} | {_fmt(n.get('hnr_db'), 1)} | {_fmt(n.get('cpp_db'), 1)} | "
                    f"{_fmt(n.get('h1_h2_db'), 1)} | {_fmt(n.get('jitter_pct'), 2)} | {_fmt(n.get('shimmer_pct'), 2)} |")
            lines.append("")
            if any(n.get("formant_confidence") == "low" for n in seg.get("sung_notes", [])):
                lines += ["\\* formant reading on a high note: low confidence", ""]
            if seg["id"] in drafts:
                d = drafts[seg["id"]]
                lines += [f"**Draft exercise:** {d['name']} — {d['pattern']}, {d['key']}, vowel {d['vowel']}",
                          *[f"- {c}" for c in d.get("cues", [])], ""]
    if lesson["exercise_drafts"]:
        lines += ["## Exercise drafts", ""]
        for d in lesson["exercise_drafts"]:
            seg = next(s for s in lesson["segments"] if s["id"] == d["segment"])
            lines.append(f"- [{ts(seg['start'])}] **{d['name']}** ({d['status']}): {d['pattern']} · {d['key']} · {d['vowel']}")
    path.write_text("\n".join(lines) + "\n")
    log("report", f"wrote {path}")
