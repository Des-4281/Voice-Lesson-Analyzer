"""Environment check: import every library, build a 5 s test clip, run each tool once.

Run with the project venv:  python check_env.py
Prints PASS/FAIL per tool. First run downloads model weights.
"""
import importlib
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLIP_DIR = HERE / "test_clip"
SR = 44100
NOTES = [60, 64, 67, 72, 67]  # C4 E4 G4 C5 G4: C major arpeggio, 1 s each

LIBS = ["torch", "torchaudio", "whisperx", "demucs", "basic_pitch", "torchcrepe",
        "parselmouth", "librosa", "allosaurus", "numpy", "yaml", "anthropic", "notion_client"]

results = []


def report(name, ok, detail=""):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def sung_ah(f0, dur):
    """Harmonic source shaped by /a/ formants (F1 700, F2 1200, F3 2600) with light vibrato."""
    t = np.arange(int(SR * dur)) / SR
    f = f0 * (1 + 0.006 * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(f) / SR
    out = np.zeros_like(t)
    for k in range(1, 40):
        fk = k * f0
        if fk > SR / 2 - 1000:
            break
        gain = sum(a / (1 + ((fk - fc) / bw) ** 2) for fc, bw, a in
                   [(700, 110, 1.0), (1200, 120, 0.6), (2600, 200, 0.25)])
        out += gain / k ** 0.5 * np.sin(k * phase)
    env = np.minimum(1, np.minimum(t / 0.05, (dur - t) / 0.05))
    return out * env


def piano(f0, dur):
    t = np.arange(int(SR * dur)) / SR
    return (np.sin(2 * np.pi * f0 * t) + 0.3 * np.sin(4 * np.pi * f0 * t)) * np.exp(-3 * t)


def make_clip():
    import soundfile as sf
    CLIP_DIR.mkdir(exist_ok=True)
    voice = np.concatenate([sung_ah(midi_hz(m), 1.0) for m in NOTES])
    keys = np.concatenate([piano(midi_hz(m), 1.0) for m in NOTES])
    voice /= np.abs(voice).max()
    keys /= np.abs(keys).max()
    mix = 0.6 * voice + 0.4 * keys
    paths = {}
    for name, sig in [("voice", voice), ("piano", keys), ("mix", mix)]:
        p = CLIP_DIR / f"{name}.wav"
        sf.write(p, (0.8 * sig).astype(np.float32), SR)
        paths[name] = p
    return paths


def run(name, fn):
    try:
        report(name, True, fn())
    except Exception as e:  # noqa: BLE001
        report(name, False, f"{type(e).__name__}: {e}")
        traceback.print_exc(limit=2)


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def t_demucs(p):
    with tempfile.TemporaryDirectory() as out:
        cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
               "-d", device(), "-o", out, str(p["mix"])]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        stems = sorted(x.name for x in Path(out).rglob("*.wav"))
        return f"stems {stems} on {device()}"


def t_whisperx(p):
    import whisperx
    model = whisperx.load_model("small", "cpu", compute_type="int8", language="en")
    audio = whisperx.load_audio(str(p["mix"]))
    res = model.transcribe(audio, batch_size=8)
    text = " ".join(s["text"].strip() for s in res["segments"])
    return f"{len(res['segments'])} segments, text={text!r}"


def t_basic_pitch(p):
    sys.path.insert(0, str(HERE))
    from analyzer.notes import run_basic_pitch
    events = run_basic_pitch(p["piano"], None)
    midis = [e["midi"] for e in events]
    return f"{len(events)} notes, midi={midis} (expected {NOTES})"


def t_torchcrepe(p):
    import librosa
    import torch
    import torchcrepe
    y, sr = librosa.load(p["voice"], sr=16000, mono=True)
    f0, per = torchcrepe.predict(torch.tensor(y)[None], sr, hop_length=160, fmin=65, fmax=1100,
                                 model="full", return_periodicity=True, device=device(),
                                 batch_size=512)
    f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy()
    voiced = f0[per > 0.5]
    meds = []
    for i in range(len(NOTES)):
        seg = f0[i * 100 + 25:(i + 1) * 100 - 25]
        meds.append(round(float(np.median(seg)), 1))
    return f"{len(voiced)}/{len(f0)} voiced frames; per-note median Hz {meds} " \
           f"(expected {[round(midi_hz(m), 1) for m in NOTES]})"


def t_allosaurus(p):
    import librosa
    import soundfile as sf
    from allosaurus.app import read_recognizer
    y, _ = librosa.load(p["voice"], sr=16000, mono=True)
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, y, 16000)
        out = read_recognizer().recognize(f.name, timestamp=True)
    phones = [line.split()[-1] for line in out.strip().splitlines()]
    return f"phones={phones}"


def t_parselmouth(p):
    import parselmouth
    snd = parselmouth.Sound(str(p["voice"]))
    part = snd.extract_part(0.25, 0.75)  # middle of first note (C4)
    fm = part.to_formant_burg(max_number_of_formants=5, maximum_formant=5500)
    f1 = fm.get_value_at_time(1, 0.25)
    f2 = fm.get_value_at_time(2, 0.25)
    hnr = parselmouth.praat.call(part.to_harmonicity_cc(), "Get mean", 0, 0)
    return f"C4 note: F1={f1:.0f} Hz, F2={f2:.0f} Hz, HNR={hnr:.1f} dB (synth target F1 700, F2 1200)"


def main():
    print(f"Python {sys.version.split()[0]}  numpy {np.__version__}")
    if sys.version_info[:2] != (3, 11):
        print("WARNING: expected Python 3.11")
    for lib in LIBS:
        run(f"import {lib}", lambda lib=lib: getattr(importlib.import_module(lib), "__version__", ""))
    try:
        import tensorflow  # noqa: F401
        print("NOTE: tensorflow is installed; Basic Pitch may be using it instead of CoreML")
    except ImportError:
        pass
    paths = make_clip()
    print(f"Test clip written to {CLIP_DIR}")
    run("Demucs", lambda: t_demucs(paths))
    run("WhisperX (small)", lambda: t_whisperx(paths))
    run("Basic Pitch", lambda: t_basic_pitch(paths))
    run("torchcrepe", lambda: t_torchcrepe(paths))
    run("Allosaurus", lambda: t_allosaurus(paths))
    run("Parselmouth formants + HNR", lambda: t_parselmouth(paths))
    failed = [n for n, ok in results if not ok]
    print(json.dumps({"passed": len(results) - len(failed), "failed": failed}, indent=2))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
