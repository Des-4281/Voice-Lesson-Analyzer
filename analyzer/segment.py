"""Stage 4, segment: label stretches as speech, singing, piano_only or silence.

v0 rule, per frame (hop_s):
  - word rate from WhisperX timestamps over a sliding window;
  - voice active = vocal stem RMS above vocal_rms_db;
  - held pitch = frame-to-frame pitch change under steady_cents (librosa.yin on the vocal stem).
  singing  = voice active, word rate below speech_words_per_s, and held pitch in most voiced frames
  speech   = word rate at or above speech_words_per_s
  piano_only = accompaniment active, otherwise silence.
Short gaps and short segments are merged so one exercise stays one segment.
All thresholds come from config.yaml.
"""
import librosa
import numpy as np

from .cache import log

OUT = "segments.json"


def _rms_db(path, sr, hop):
    y, _ = librosa.load(path, sr=sr, mono=True)
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop, center=True)[0]
    return y, librosa.amplitude_to_db(rms, ref=1.0)


def _frame_labels(cache, cfg, transcript, duration):
    sr = 16000
    hop = int(cfg["hop_s"] * sr)
    n = int(np.ceil(duration / cfg["hop_s"]))
    y_voc, voc_db = _rms_db(cache.path("vocals.wav"), sr, hop)
    _, pno_db = _rms_db(cache.path("accompaniment.wav"), sr, hop)
    f0 = librosa.yin(y_voc, fmin=65, fmax=1100, sr=sr, frame_length=2048, hop_length=hop)

    def fit(a):
        return np.pad(a[:n], (0, max(0, n - len(a))), constant_values=a.min() if len(a) else 0)

    voc_db, pno_db, f0 = fit(voc_db), fit(pno_db), fit(f0)
    voice = voc_db > cfg["vocal_rms_db"]
    piano = pno_db > cfg["piano_rms_db"]

    cents = np.abs(1200 * np.diff(np.log2(np.maximum(f0, 1e-6)), prepend=np.log2(max(f0[0], 1e-6))))
    held = voice & (cents < cfg["steady_cents"])

    # word rate: words whose midpoint falls in each frame, smoothed over window_s
    counts = np.zeros(n)
    for w in transcript["words"]:
        i = int(((w["start"] + w["end"]) / 2) / cfg["hop_s"])
        if 0 <= i < n:
            counts[i] += 1
    win = max(1, int(cfg["window_s"] / cfg["hop_s"]))
    kernel = np.ones(win)
    word_rate = np.convolve(counts, kernel, "same") / cfg["window_s"]
    held_frac = np.convolve(held.astype(float), kernel, "same") / \
        np.maximum(np.convolve(voice.astype(float), kernel, "same"), 1)

    labels = np.full(n, "silence", dtype=object)
    labels[piano] = "piano_only"
    labels[word_rate >= cfg["speech_words_per_s"]] = "speech"
    singing = voice & (word_rate < cfg["speech_words_per_s"]) & (held_frac >= cfg["steady_fraction"])
    labels[singing] = "singing"
    return labels


def _runs(labels, hop):
    runs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append([labels[start], start * hop, i * hop])
            start = i
    return runs


def _merge(runs, cfg):
    def collapse(rs):
        out = []
        for r in rs:
            if out and out[-1][0] == r[0]:
                out[-1][2] = r[2]
            else:
                out.append(list(r))
        return out

    # 1) short gaps between two runs of the same kind join them
    for i in range(1, len(runs) - 1):
        a, gap, b = runs[i - 1], runs[i], runs[i + 1]
        if a[0] == b[0] and gap[2] - gap[1] < cfg["merge_gap_s"]:
            gap[0] = a[0]
    runs = collapse(runs)
    # 2) segments under min_segment_s are absorbed into the longer neighbour
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i, r in enumerate(runs):
            if r[2] - r[1] < cfg["min_segment_s"]:
                nbrs = [j for j in (i - 1, i + 1) if 0 <= j < len(runs)]
                j = max(nbrs, key=lambda k: runs[k][2] - runs[k][1])
                r[0] = runs[j][0]
                runs = collapse(runs)
                changed = True
                break
    return runs


def run(cache, cfg, transcript, duration):
    if cache.has(OUT):
        log("segment", "cached, skipping")
        return cache.load(OUT)
    labels = _frame_labels(cache, cfg, transcript, duration)
    runs = _merge(_runs(labels, cfg["hop_s"]), cfg)
    segments = []
    for i, (kind, start, end) in enumerate(runs, 1):
        end = min(end, duration)
        seg = {"id": f"s{i:03d}", "start": round(start, 2), "end": round(end, 2), "kind": kind}
        if kind == "speech":
            seg["speaker"] = None  # speaker labels (pyannote) are out of scope for v0
            seg["text"] = " ".join(w["word"] for w in transcript["words"]
                                   if start <= (w["start"] + w["end"]) / 2 < end).strip()
        segments.append(seg)
    cache.save(OUT, segments)
    counts = {k: sum(s["kind"] == k for s in segments) for k in ("speech", "singing", "piano_only", "silence")}
    log("segment", f"{len(segments)} segments {counts}")
    return segments
