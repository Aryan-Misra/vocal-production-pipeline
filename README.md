# Vocal Production Pipeline

Python tools for tuning, timing and cleaning multi-take vocal recordings, built on signal processing (pYIN pitch tracking, dynamic time warping and Praat PSOLA resynthesis) with automated quality checks at every step.

**Not included:** audio and session data. This repo is the code only. Scripts read takes from `audio/` and write to `out/`.

## Results

- Held notes went from 30–50 cents median pitch error to about 1 cent across 8-take harmony stacks, while keeping natural vibrato and slides.
- 85–100% of word endings land within 40 ms of the reference part, with no time-stretching inside the voice.
- Every automated check was tested on a planted defect before it was trusted.

## Pipeline

Each script in [`pipeline/`](pipeline) handles one step and runs on one take at a time:

| Step | Script | What it does |
|---|---|---|
| 1. Clean | `ws_denoise.py` | Rumble high-pass, gentle spectral noise reduction, gating between lines |
| 2. Track pitch | `ws_pitch.py` | pYIN pitch of every take, matched to its harmony part |
| 3. Align | `ws_align.py` | DTW alignment of each take to the lead and to the reference part |
| 4. Time | `ws_time.py`, `ws_taper.py` | Moves whole words onto the lead's timing, cutting only in real gaps (no stretching) |
| 5. Tune | `ws_tune.py` | One smooth correction per note, resynthesized with Praat PSOLA; slides and wrong-note recoveries handled separately |
| 6. Check | `ws_check.py`, `ws_sylcheck.py`, `ws_ends.py` | Held-note pitch error, added pitch jumps, per-note level, line endings |
| 7. Export | `ws_export.py` | Loudness matching (BS.1770) and a sample-for-sample read-back check |

## Other folders

- [`harmony/`](harmony): chord detection from separated stems (pYIN bass tracking plus per-stem constant-Q pitch-class strengths).
- [`hand-vocoder/`](hand-vocoder): an experimental real-time vocoder controlled by opening and closing a hand in front of a webcam.

## Techniques

- **Pitch:** tracking with pYIN and Praat; correction with Praat PSOLA (pitch-tier scaling), one constant correction per note, with special handling for slides and wrong-note recoveries.
- **Timing:** DTW alignment. Whole words are moved only within natural gaps; nothing is stretched.
- **Loudness:** LUFS matching (BS.1770).

Related research code: [ai-music-research](https://github.com/Aryan-Misra/ai-music-research)
