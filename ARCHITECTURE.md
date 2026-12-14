# Voice Lesson Analyzer architecture

Dec 13, 2026 · @David Solorio

## Overview

The Voice Lesson Analyzer turns one lesson recording into three aligned streams (words, notes, and vowels with phonation), so exercises can be pulled out without re-listening to the whole lesson.

- **Talking parts:** a timestamped transcript with speaker labels (teacher or student).
- **Singing and exercise parts:** the pattern the piano played, the pitch actually sung, the vowel, and phonation measures.
- **Output:** draft exercise entries in the same format as the Notion "Vocal Exercises Comprehensive List" (name, pattern, key, vowel, teacher's cues, source lesson), which get approved before they're saved.

Goals for v0:

1. One command per recording: `analyze.py lesson.m4a`.
2. Runs locally on a Mac with no paid APIs, except one Claude call to draft exercises.
3. Every number links back to a timestamp, so any claim can be checked by ear.

## Pipeline

Each stage reads the previous stage's output from a per-lesson cache folder and writes its own, so a rerun skips finished stages.

1. **Ingest:** convert any input (m4a, mp3, wav) to mono WAV with ffmpeg, at 44.1 kHz for analysis and 16 kHz for speech models.
2. **Separate:** Demucs (`htdemucs`) splits the recording into a voice stem and an accompaniment stem (the teacher's piano).
3. **Transcribe:** WhisperX on the original mix gives the transcript with word-level timestamps. Speaker labels (teacher vs student) come from pyannote and are optional for v0.
4. **Segment:** label each stretch `speech`, `singing`, `piano_only` or `silence`.
   - v0 rule: singing = voiced stretches with steady pitch held across notes, where Whisper finds few real words; speech = dense word timestamps.
   - Merge gaps under about 1 s so one exercise stays one segment.
5. **Notes, per singing segment:**
   - Basic Pitch on the accompaniment stem gives note events, which become the exercise pattern (scale degrees) and starting key.
   - torchcrepe (or `librosa.pyin` as a fallback) on the voice stem gives the sung pitch line. Each sung note is compared to the nearest piano note in cents.
6. **Vowels, per sung note:**
   - Allosaurus gives IPA phone labels from the voice stem.
   - Parselmouth gives F1 and F2 formants over the steady middle of each note, plotted later on a vowel chart.
7. **Phonation, per sung note:** Parselmouth measures HNR, CPP, H1–H2, jitter and shimmer.
8. **Draft exercises:** for each singing segment, Claude gets the transcript from the 60 s before it plus the segment's pattern, key, vowel and measures. It writes one draft exercise in the Notion exercise format.
9. **Report:** a `lesson.json` with everything, a Markdown report, and (after approval) Notion pages.

## Libraries and access check

Every library is free on PyPI and installed together in a Python 3.11 test environment. Three version conflicts must be pinned around. The test covered installs and imports on Linux only: no models were downloaded or run, and the pin fixes below were not re-verified.

| Library | Job | Version tested | Result |
| --- | --- | --- | --- |
| [Demucs](https://github.com/facebookresearch/demucs) | Voice / piano separation | 4.1.0 | Imports OK |
| [WhisperX](https://github.com/m-bain/whisperX) (faster-whisper 1.2.1) | Transcript, word timestamps | 3.7.2 | Imports OK; its pyannote dependency breaks on torchaudio 2.9+ |
| [Basic Pitch](https://github.com/spotify/basic-pitch) | Piano notes to MIDI | 0.4.0 | Fails on Linux: pulls TensorFlow, which needs NumPy below 2 |
| [torchcrepe](https://github.com/maxrmorrison/torchcrepe) | Sung pitch line | 0.0.24 | Fails: needs `pkg_resources` (setuptools below 81) |
| [Parselmouth](https://github.com/YannickJadoul/Parselmouth) (Praat) | Formants, HNR, CPP, jitter, shimmer | 0.4.7 | Imports OK |
| [Allosaurus](https://github.com/xinjli/allosaurus) | IPA phones from audio | 1.0.2 | Imports OK |
| [librosa](https://librosa.org) | Audio loading, `pyin` pitch fallback | 0.11.0 | Imports OK |
| transformers | Optional wav2vec2 phoneme model | 5.27.1 | Imports OK |

**Pins that fix the conflicts:**

- **Python 3.11 on the Mac.** On macOS with 3.11, Basic Pitch uses CoreML and skips TensorFlow. On 3.12+ it pulls `tensorflow-macos`, which brings back the NumPy conflict. Fallback: run Basic Pitch in its own venv as a subprocess.
- **`torch==2.8.0` and `torchaudio==2.8.0`, matched.** An unpinned install picked torch 2.15 with torchaudio 2.11, which don't match, and torchaudio 2.9+ drops `AudioMetaData`, which pyannote 3.4 still uses.
- **`setuptools<81`** for torchcrepe, or skip torchcrepe and use `librosa.pyin`.

**Model downloads on first run** (not tested here):

- Whisper weights from Hugging Face.
- Demucs `htdemucs` weights.
- Allosaurus's universal model.
- Basic Pitch and torchcrepe weights ship inside their packages.
- pyannote speaker labels are gated: they need a Hugging Face token plus accepting the terms on the `pyannote/speaker-diarization-3.1` model page. Leave this out of v0.

**Mac notes:** faster-whisper runs on CPU on a Mac (use `compute_type="int8"`); Demucs and torchcrepe can use `mps`.

**Licenses:** fine for personal use. Parselmouth is GPL-3.0, so check every library's license before selling this as a product.

## Data model and outputs

One `lesson.json` per recording holds every stage's output. Every item carries `start` and `end` in seconds, so it can be played back.

```json
{
  "lesson": {"id": "2026-12-10-claire", "file": "lesson.m4a", "teacher": "Claire", "date": "2026-12-10", "duration_s": 3540},
  "segments": [
    {"id": "s012", "start": 612.4, "end": 671.9, "kind": "speech",
     "speaker": "teacher", "text": "Let's slur an ah up the arpeggio into head voice..."},
    {"id": "s013", "start": 672.0, "end": 731.5, "kind": "singing",
     "piano_notes": [{"midi": 60, "start": 672.1, "end": 672.5}],
     "pattern": {"degrees": [1, 3, 5, 8, 5, 3, 1], "start_note": "C4", "step": "up a half step", "range": "C4-G5"},
     "sung_notes": [{"start": 672.2, "end": 672.6, "target": "C4", "median_hz": 262.1, "cents_off": 2,
                     "phones": "ɑ", "f1_hz": 710, "f2_hz": 1180,
                     "hnr_db": 18.4, "cpp_db": 12.1, "h1_h2_db": 4.2, "jitter_pct": 0.6, "shimmer_pct": 3.1}]}
  ],
  "exercise_drafts": [
    {"segment": "s013", "name": "Ah arpeggio slur into head voice", "pattern": "1-3-5-8-5-3-1",
     "key": "C major, up by half steps", "vowel": "ah", "cues": ["breath support, not tension", "chin up on high notes"],
     "status": "draft"}
  ]
}
```

(The values above show the shape of the data, not real measurements.)

**Outputs:**

- **`report.md`:** the transcript for speech segments, a table for each singing segment (note, target, cents off, vowel, HNR), and the draft exercises with timestamps.
- **Notion lesson page:** the same content as `report.md`.
- **Notion exercise entries, only after approval:** one row per approved draft in the "Vocal Exercises Comprehensive List". Its details page follows the existing format: a `Lesson: <name>` line, then a `## Description` with the pattern, the key and the teacher's cues.

## v0 scope and build order

v0 is a command-line script that takes one recording and produces `lesson.json` plus `report.md`. Notion and a UI come after the analysis is trusted.

1. **`check_env.py` first.** Import every library and run each on a 5-second test clip, so every model downloads and runs once. Nothing else gets built until this passes on the Mac.
2. **Ingest and cache:** ffmpeg conversion and the per-lesson cache folder.
3. **Separate:** Demucs stems.
4. **Transcribe:** WhisperX, no speaker labels yet.
5. **Segment:** the speech/singing rule, with tunable thresholds in `config.yaml`.
6. **Notes:** Basic Pitch on the piano stem, sung pitch on the voice stem, cents off per note.
7. **Vowels and phonation:** Allosaurus phones, then Parselmouth formants and measures per sung note.
8. **Report:** `report.md` writer.
9. **Exercise drafts:** one Claude API call per singing segment.
10. **Notion:** lesson page, plus an approve step that adds exercises to the list.

**Done for v0** means one real lesson runs end to end, and the report's timestamps land on the right moments when checked by ear.

**Later:** speaker labels, a timeline UI with piano roll and vowel chart, batch runs over a folder of lessons.

## Build prompt for Claude Code

Paste this into Claude Code from an empty project folder, along with this doc (export it as Markdown and save it as `ARCHITECTURE.md` in the folder).

```markdown
Build v0 of the Voice Lesson Analyzer described in ARCHITECTURE.md. Read it fully before writing code.

Target: my Mac, Python 3.11 only (Basic Pitch skips TensorFlow on macOS only with 3.11).

Step 1, before anything else:
- Create a venv with Python 3.11 and a requirements.txt with these pins:
  torch==2.8.0, torchaudio==2.8.0, whisperx==3.7.2, demucs==4.1.0, basic-pitch==0.4.0,
  torchcrepe==0.0.24, setuptools<81, praat-parselmouth==0.4.7, librosa==0.11.0,
  allosaurus==1.0.2, numpy>=2.0.2,<2.1, pyyaml, anthropic, notion-client.
- Write check_env.py: import every library, generate a 5-second test clip
  (a synthetic sung "ah" on a C major arpeggio over sine piano tones), and run each tool on it
  (Demucs, WhisperX small model, Basic Pitch, torchcrepe, Allosaurus, Parselmouth formants and HNR).
  Print PASS/FAIL per tool with the error.
- Run it and fix install problems before moving on. If Basic Pitch still pulls TensorFlow,
  move it to its own venv and call it as a subprocess. If torchcrepe fails, use librosa.pyin.
- Stop and show me the check_env output.

Then build the pipeline in the order in "v0 scope and build order":
- One module per stage under analyzer/, each reading and writing the per-lesson cache folder
  so reruns skip finished stages.
- Entry point: python analyze.py path/to/lesson.m4a --teacher Claire
- Thresholds (segment gap, minimum note length, pitch confidence) live in config.yaml.
- Output lesson.json in the shape in "Data model and outputs", plus report.md.
- Use mps where a library supports it; faster-whisper uses CPU with compute_type="int8".
- No speaker labels (pyannote) in v0.
- Exercise drafting: one Claude API call per singing segment (key from ANTHROPIC_API_KEY),
  given the 60 s of transcript before it plus the segment's pattern, key, vowel and measures.
  Return JSON matching exercise_drafts.
- Notion comes last and only after I approve: push the lesson page, then approved exercises
  to my "Vocal Exercises Comprehensive List" in the existing details-page format.

After each stage, run it on the test clip and tell me what it produced before starting the next.
Don't invent numbers in reports; every value must come from a tool's output.
```

## Risks and open questions

The biggest risk is vowel analysis on high head-voice notes, where formant readings get unreliable.

- **Formants at high pitch:** once the sung pitch rises past roughly 350–400 Hz, harmonics are spaced too widely for a clean F1 reading, and the estimate snaps to a harmonic. Flag vowel data on high notes as low confidence instead of hiding it.
- **Phone recognizers are trained on speech.** How well Allosaurus or wav2vec2 label sung vowels is unknown. Test on a few exercises with known vowels before trusting the labels.
- **Speech vs singing:** the v0 rule will mislabel some stretches, like a teacher singing a demo or talking over the piano. Thresholds live in `config.yaml` for tuning.
- **Recording quality:** a phone recording with the piano close to the mic may separate poorly. Check the Demucs stems by ear on the first lesson.
- **Runtime:** unknown on the Mac. Time one full lesson; if it's slow, use a smaller Whisper model.
- **Open question:** do lessons get recorded on the phone or through the interface? That affects separation quality.
- **Open question:** should the teacher's demos be analyzed too, as a reference to compare against?
