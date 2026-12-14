"""Stage 1, ingest: convert any input to mono WAV at 44.1 kHz (analysis) and 16 kHz (speech)."""
import shutil
import subprocess

import soundfile as sf

from .cache import log

OUT = ("audio_44k.wav", "audio_16k.wav", "ingest.json")


def run(src, cache, cfg, meta):
    if cache.has(*OUT):
        log("ingest", "cached, skipping")
        return cache.load("ingest.json")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found; install it with `brew install ffmpeg`")
    for name, sr in (("audio_44k.wav", cfg["analysis_sr"]), ("audio_16k.wav", cfg["speech_sr"])):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                        "-ac", "1", "-ar", str(sr), str(cache.path(name))], check=True)
    info = sf.info(cache.path("audio_44k.wav"))
    data = {**meta, "duration_s": round(info.frames / info.samplerate, 2)}
    cache.save("ingest.json", data)
    log("ingest", f"{data['duration_s']} s of audio")
    return data
