"""Stage 3, transcribe: WhisperX on the original mix, word-level timestamps. No speaker labels in v0."""
from .cache import log

OUT = "transcript.json"


def run(cache, cfg):
    if cache.has(OUT):
        log("transcribe", "cached, skipping")
        return cache.load(OUT)
    import whisperx
    audio = whisperx.load_audio(str(cache.path("audio_16k.wav")))
    log("transcribe", f"whisper {cfg['model']} on cpu/{cfg['compute_type']}")
    model = whisperx.load_model(cfg["model"], "cpu", compute_type=cfg["compute_type"],
                                language=cfg.get("language"))
    result = model.transcribe(audio, batch_size=cfg["batch_size"])
    lang = result["language"]
    align_model, align_meta = whisperx.load_align_model(language_code=lang, device="cpu")
    aligned = whisperx.align(result["segments"], align_model, align_meta, audio, "cpu",
                             return_char_alignments=False)
    words = [{"word": w["word"], "start": round(w["start"], 3), "end": round(w["end"], 3),
              "score": round(w.get("score", 0.0), 3)}
             for seg in aligned["segments"] for w in seg.get("words", [])
             if "start" in w and "end" in w]  # numbers/symbols can come back unaligned
    segments = [{"start": round(s["start"], 3), "end": round(s["end"], 3), "text": s["text"].strip()}
                for s in aligned["segments"]]
    data = {"language": lang, "segments": segments, "words": words}
    cache.save(OUT, data)
    log("transcribe", f"{len(segments)} segments, {len(words)} aligned words")
    return data
