"""Stage 2, separate: Demucs htdemucs splits the mix into a voice stem and an accompaniment stem."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .cache import log

OUT = ("vocals.wav", "accompaniment.wav")


def _device(want):
    if want == "mps":
        import torch
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return want


def run(cache, cfg):
    if cache.has(*OUT):
        log("separate", "cached, skipping")
        return
    dev = _device(cfg.get("device", "cpu"))
    log("separate", f"running Demucs {cfg['model']} on {dev}")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", cfg["model"],
                        "-d", dev, "-o", tmp, str(cache.path("audio_44k.wav"))], check=True)
        stem_dir = Path(tmp) / cfg["model"] / "audio_44k"
        shutil.move(stem_dir / "vocals.wav", cache.path("vocals.wav"))
        shutil.move(stem_dir / "no_vocals.wav", cache.path("accompaniment.wav"))
    log("separate", "wrote vocals.wav and accompaniment.wav")
