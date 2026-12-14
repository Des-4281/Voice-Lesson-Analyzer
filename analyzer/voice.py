"""Stage 6-7, vowels and phonation per sung note.

Allosaurus gives IPA phones on the vocal stem; Parselmouth (Praat) gives F1/F2 over the steady middle
of each note, plus HNR, CPP, H1-H2, jitter and shimmer. A measure that fails is stored as null,
never estimated. Formants above high_pitch_hz are flagged low confidence (harmonics too sparse).
"""
import tempfile

import librosa
import numpy as np
import parselmouth
import soundfile as sf
from parselmouth.praat import call

from .cache import log

OUT = "voice.json"


def _safe(fn):
    try:
        v = fn()
        return None if v is None or not np.isfinite(v) else round(float(v), 2)
    except Exception:  # noqa: BLE001  (Praat raises on unvoiced / too-short parts)
        return None


def _phones(y, sr, offset, recognizer):
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, y, sr)
        out = recognizer.recognize(f.name, timestamp=True)
    phones = []
    for line in out.strip().splitlines():
        start, dur, phone = line.split()
        phones.append({"t": offset + float(start), "dur": float(dur), "phone": phone})
    return phones


def _h1_h2(part, f0):
    y = part.values[0]
    sr = part.sampling_frequency
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), n=max(len(y), 8192)))
    freqs = np.fft.rfftfreq(max(len(y), 8192), 1 / sr)

    def peak_db(f):
        band = (freqs > f * 0.9) & (freqs < f * 1.1)
        return 20 * np.log10(spec[band].max() + 1e-12)

    return peak_db(f0) - peak_db(2 * f0)


def measure(snd, note, cfg):
    dur = note["end"] - note["start"]
    trim = dur * (1 - cfg["steady_portion"]) / 2
    t0, t1 = note["start"] + trim, note["end"] - trim
    part = snd.extract_part(t0, t1, preserve_times=False)
    f0 = note["median_hz"]
    fm = part.to_formant_burg(max_number_of_formants=5, maximum_formant=cfg["max_formant_hz"])
    m = {
        "f1_hz": _safe(lambda: call(fm, "Get mean", 1, 0, 0, "hertz")),
        "f2_hz": _safe(lambda: call(fm, "Get mean", 2, 0, 0, "hertz")),
        "formant_confidence": "low" if f0 > cfg["high_pitch_hz"] else "normal",
        "hnr_db": _safe(lambda: call(part.to_harmonicity_cc(), "Get mean", 0, 0)),
        "cpp_db": _safe(lambda: call(call(part, "To PowerCepstrogram", 60, 0.002, 5000, 50),
                                     "Get CPPS", "yes", 0.02, 0.0005, 60, 330, 0.05,
                                     "parabolic", 0.001, 0.05, "Exponential decay", "Robust slow")),
        "h1_h2_db": _safe(lambda: _h1_h2(part, f0)),
    }
    pp = _safe_obj(lambda: call(part, "To PointProcess (periodic, cc)", 65, 1100))
    m["jitter_pct"] = _safe(lambda: 100 * call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)) if pp else None
    m["shimmer_pct"] = _safe(lambda: 100 * call([part, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)) if pp else None
    return m


def _safe_obj(fn):
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return None


def run(cache, cfg, segments, notes):
    if cache.has(OUT):
        log("voice", "cached, skipping")
        return cache.load(OUT)
    from allosaurus.app import read_recognizer
    recognizer = read_recognizer()
    snd = parselmouth.Sound(str(cache.path("vocals.wav")))
    sr = 16000
    y_all, _ = librosa.load(cache.path("vocals.wav"), sr=sr, mono=True)
    out = {}
    for seg in segments:
        if seg["id"] not in notes:
            continue
        y = y_all[int(seg["start"] * sr):int(seg["end"] * sr)]
        phones = _phones(y, sr, seg["start"], recognizer)
        per_note = []
        for n in notes[seg["id"]]["sung_notes"]:
            inside = [p["phone"] for p in phones if n["start"] <= p["t"] < n["end"]]
            per_note.append({"phones": " ".join(inside) or None, **measure(snd, n, cfg)})
        out[seg["id"]] = per_note
        log("voice", f"{seg['id']}: {len(phones)} phones, {len(per_note)} notes measured")
    cache.save(OUT, out)
    return out
