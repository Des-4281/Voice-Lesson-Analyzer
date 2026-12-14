"""Stage 5, notes: piano pattern from Basic Pitch, sung pitch from torchcrepe (or librosa.pyin),
and cents off for each sung note against the nearest piano note."""
import json
import subprocess
import sys

import librosa
import numpy as np

from .cache import log

PIANO_OUT = "piano_notes.json"
OUT = "notes.json"

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
DEGREES = {0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "#4", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7"}

_BP_SCRIPT = """
import json, sys
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict
_, _, events = predict(sys.argv[1], ICASSP_2022_MODEL_PATH)
print(json.dumps([{"start": float(s), "end": float(e), "midi": int(p), "amplitude": float(a)}
                  for s, e, p, a, _ in events]))
"""


def note_name(midi):
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def run_basic_pitch(wav, python=None):
    """Basic Pitch note events. Runs as a subprocess so it can live in its own venv if needed."""
    out = subprocess.run([python or sys.executable, "-c", _BP_SCRIPT, str(wav)],
                         check=True, capture_output=True, text=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def _degree(semitones):
    octave, pc = divmod(semitones, 12)
    d = DEGREES[pc]
    if octave == 0:
        return d
    if pc == 0 and octave == 1:
        return "8"
    return f"{d}{'+' * octave if octave > 0 else '-' * -octave}"


def _pattern(piano, cfg):
    """Reduce piano notes to a melody (top note per onset cluster), then find the repeating figure."""
    if not piano:
        return None, []
    melody, cluster = [], [piano[0]]
    for n in piano[1:]:
        if n["start"] - cluster[0]["start"] <= cfg["onset_cluster_s"]:
            cluster.append(n)
        else:
            melody.append(max(cluster, key=lambda x: x["midi"]))
            cluster = [n]
    melody.append(max(cluster, key=lambda x: x["midi"]))
    mids = [n["midi"] for n in melody]
    ivs = np.diff(mids).tolist()
    # smallest period p whose interval sequence repeats (allowing a transposition step between reps)
    period = len(mids)
    for p in range(2, len(mids) // 2 + 1):
        if all(ivs[i] == ivs[i + p] for i in range(len(ivs) - p) if (i + 1) % p != 0):
            period = p
            break
    first = mids[:period]
    pattern = {
        "degrees": [_degree(m - first[0]) for m in first],
        "start_note": note_name(first[0]),
        "range": f"{note_name(min(mids))}-{note_name(max(mids))}",
        "step": None,
    }
    starts = mids[::period]
    if len(starts) > 1:
        steps = set(np.diff(starts).tolist())
        if len(steps) == 1:
            s = steps.pop()
            pattern["step"] = f"{'up' if s > 0 else 'down'} {abs(s)} semitone{'s' if abs(s) != 1 else ''}"
        else:
            pattern["step"] = "mixed: " + ", ".join(f"{s:+d}" for s in sorted(steps))
    return pattern, melody


def _pitch_track(y, sr, cfg):
    hop = int(cfg["pitch_hop_s"] * sr)
    if cfg["pitch_method"] == "torchcrepe":
        try:
            import torch
            import torchcrepe
            dev = "mps" if cfg.get("device") == "mps" and torch.backends.mps.is_available() else "cpu"
            f0, per = torchcrepe.predict(torch.tensor(y)[None], sr, hop_length=hop,
                                         fmin=cfg["fmin_hz"], fmax=cfg["fmax_hz"], model=cfg["crepe_model"],
                                         return_periodicity=True, device=dev, batch_size=512)
            return f0[0].cpu().numpy(), per[0].cpu().numpy(), "torchcrepe"
        except ImportError:
            log("notes", "torchcrepe unavailable, falling back to librosa.pyin")
    f0, _, prob = librosa.pyin(y, fmin=cfg["fmin_hz"], fmax=cfg["fmax_hz"], sr=sr, hop_length=hop)
    return np.nan_to_num(f0), prob, "pyin"


def _sung_notes(f0, conf, offset, cfg):
    hop = cfg["pitch_hop_s"]
    voiced = (conf >= cfg["pitch_confidence"]) & (f0 > 0)
    midi = np.where(voiced, librosa.hz_to_midi(np.maximum(f0, 1e-6)), np.nan)
    notes, cur = [], []

    def close():
        if len(cur) * hop >= cfg["min_note_s"]:
            hz = f0[cur]
            notes.append({"start": round(offset + cur[0] * hop, 3), "end": round(offset + (cur[-1] + 1) * hop, 3),
                          "median_hz": round(float(np.median(hz)), 1)})

    for i, m in enumerate(midi):
        if np.isnan(m) or (cur and abs(m - np.nanmedian(midi[cur])) > cfg["note_split_semitones"]):
            close()
            cur = [] if np.isnan(m) else [i]
        else:
            cur.append(i)
    close()
    return notes


def _target(note, piano):
    """Nearest piano note: one sounding at the sung onset, else the latest before it (within 2 s).
    The singer may be an octave off the piano, so the target is that pitch class in the nearest octave."""
    mid = (note["start"] + note["end"]) / 2
    cands = [p for p in piano if p["start"] <= mid <= p["end"]] or \
        [p for p in piano if 0 <= note["start"] - p["start"] <= 2.0][-1:]
    if not cands:
        return None, None
    sung_midi = librosa.hz_to_midi(note["median_hz"])
    best = min((p["midi"] + 12 * k for p in cands for k in range(-3, 4)), key=lambda m: abs(m - sung_midi))
    cents = 1200 * np.log2(note["median_hz"] / librosa.midi_to_hz(best))
    return note_name(int(best)), int(round(cents))


def run(cache, cfg, segments):
    if cache.has(OUT):
        log("notes", "cached, skipping")
        return cache.load(OUT)
    if not cache.has(PIANO_OUT):
        log("notes", "Basic Pitch on accompaniment stem")
        events = run_basic_pitch(cache.path("accompaniment.wav"), cfg.get("basic_pitch_python"))
        cache.save(PIANO_OUT, events)
    events = [e for e in cache.load(PIANO_OUT)
              if e["end"] - e["start"] >= cfg["min_note_s"] and e["amplitude"] >= cfg["piano_min_amplitude"]]
    events.sort(key=lambda e: e["start"])

    sr = 16000
    y_all, _ = librosa.load(cache.path("vocals.wav"), sr=sr, mono=True)
    out = {}
    for seg in segments:
        if seg["kind"] != "singing":
            continue
        piano = [e for e in events if seg["start"] <= e["start"] < seg["end"]]
        pattern, _ = _pattern(piano, cfg)
        y = y_all[int(seg["start"] * sr):int(seg["end"] * sr)]
        f0, conf, method = _pitch_track(y, sr, cfg)
        sung = _sung_notes(f0, conf, seg["start"], cfg)
        for n in sung:
            n["target"], n["cents_off"] = _target(n, piano)
        out[seg["id"]] = {
            "piano_notes": [{"midi": e["midi"], "start": round(e["start"], 3), "end": round(e["end"], 3)} for e in piano],
            "pattern": pattern,
            "pitch_method": method,
            "sung_notes": sung,
        }
        log("notes", f"{seg['id']}: {len(piano)} piano notes, {len(sung)} sung notes ({method})")
    cache.save(OUT, out)
    return out
