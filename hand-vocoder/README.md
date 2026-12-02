# Hand Vocoder

Open your hand in the webcam → your voice turns into a vocoder.
Close your hand (or move it out of frame) → normal voice again.

## Run it

1. Put on **headphones** (plugged into the Focusrite).
2. Turn **Direct Monitor OFF** on the Focusrite, or you'll hear your dry voice on top.
3. Double-click `run.bat` (or in a terminal: `.venv\Scripts\python hand_vocoder.py`).
4. A camera window opens. Sing/talk, then open your hand.

Keys (click the camera window first): `1` = Dm9 chord, `2` = Gm9 chord, `q` = quit.

## If something's off

| Problem | Fix |
|---|---|
| No sound / wrong mic | `run.bat --list`, then e.g. `run.bat --input Focusrite --output Focusrite` |
| Mic is on input 2 of the Focusrite | `run.bat --channel 1` |
| Wrong webcam | `run.bat --camera 1` |
| Send it to Discord/OBS | `run.bat --output "CABLE Input"`, then pick "CABLE Output" as the mic in that app |

## How it works (plain English)

- **Hand tracking**: MediaPipe finds 21 points on your hand. A finger counts as "open" if
  its tip is farther from your wrist than its middle knuckle. 3–4 open fingers = ON,
  0–1 = OFF (the gap in between stops it flickering).
- **Vocoder**: your voice and a synth chord are each split into 24 frequency bands.
  In each band, the synth gets turned up/down to match how loud your voice is there,
  so the synth "speaks" your words. The very high "s/t/sh" part of your voice is mixed
  back in so words stay understandable.
- **Fade**: the effect fades in/out over 40 ms so it doesn't click.

Setup: Python 3.12 venv in `.venv` with mediapipe 0.10.21, opencv-python, sounddevice, numpy, scipy.
