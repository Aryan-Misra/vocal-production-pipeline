"""Hand-controlled vocoder.

Open your hand in front of the webcam -> your voice turns into a vocoder (robot choir).
Close your hand (or take it out of frame) -> back to your normal voice.

Run:   .venv\\Scripts\\python hand_vocoder.py
Keys (click the camera window first):
    1 = Dm9 chord   2 = Gm9 chord   q or Esc = quit
Options:
    --list            show audio devices and exit
    --input  NAME/ID  mic device   (default: Windows default mic)
    --output NAME/ID  output device (default: Windows default speakers/headphones)
    --channel N       which input channel your mic is on (0 = input 1, 1 = input 2)
    --camera N        webcam number (default 0)

Wear headphones, or the speakers will feed back into the mic.
"""
import argparse
import sys

import cv2
import mediapipe as mp
import numpy as np
import scipy.signal as sig
import sounddevice as sd

# Carrier chords (MIDI note numbers). These are the two chords from "Stardust".
CHORDS = {
    "Dm9": [38, 50, 53, 57, 60, 64],  # D2 D3 F3 A3 C4 E4
    "Gm9": [43, 55, 58, 62, 65, 69],  # G2 G3 Bb3 D4 F4 A4
}

BLOCK = 256           # audio samples per callback (~5 ms at 48 kHz)
FADE_SECONDS = 0.04   # how fast the effect fades in/out (avoids clicks)


def midi_to_hz(notes):
    return 440.0 * 2.0 ** ((np.asarray(notes, dtype=float) - 69) / 12)


class Vocoder:
    """Classic channel vocoder.

    Your voice (the "modulator") and a synth chord (the "carrier") are each split into
    the same set of frequency bands. In every band we measure how loud your voice is and
    turn the synth's band up/down by that amount. Summed back up, the synth "speaks".
    """

    def __init__(self, sr, n_bands=24, fmin=80.0, fmax=7000.0):
        self.sr = sr
        edges = np.geomspace(fmin, min(fmax, sr * 0.45), n_bands + 1)
        centers = np.sqrt(edges[:-1] * edges[1:])
        self.bands = [sig.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
                      for lo, hi in zip(edges[:-1], edges[1:])]
        # A sawtooth has less energy in high bands; boost them so the result isn't muffled.
        self.band_gain = np.sqrt(centers / centers[0])
        self.zi_mod = [np.zeros((s.shape[0], 2)) for s in self.bands]
        self.zi_car = [np.zeros((s.shape[0], 2)) for s in self.bands]

        # Envelope follower: rectify, then a 10 ms smoothing filter.
        a = np.exp(-1.0 / (0.010 * sr))
        self.env_b, self.env_a = [1.0 - a], [1.0, -a]
        self.zi_env = [np.zeros(1) for _ in self.bands]

        # "s", "t", "sh" sounds have no pitch, so pass the very top of the voice through
        # directly. This keeps words understandable.
        self.hiss_sos = sig.butter(4, min(6000.0, sr * 0.4), btype="highpass", fs=sr, output="sos")
        self.zi_hiss = np.zeros((self.hiss_sos.shape[0], 2))

        self.set_chord("Dm9")
        self.wet = 0.0      # current effect amount (0 = dry voice, 1 = full vocoder)
        self.target = 0.0   # set by the hand tracker
        self.fade_step = 1.0 / (FADE_SECONDS * sr)
        self.makeup = 14.0  # loudness match between vocoded and dry voice (tuned offline)

    def set_chord(self, name):
        self.chord = name
        self.freqs = midi_to_hz(CHORDS[name])
        self.phases = np.zeros(len(self.freqs))

    def _carrier(self, n):
        steps = np.arange(1, n + 1)
        ph = (self.phases[:, None] + (self.freqs / self.sr)[:, None] * steps) % 1.0
        self.phases = ph[:, -1]
        saw = (2.0 * ph - 1.0).sum(axis=0) / len(self.freqs)
        return saw + 0.03 * np.random.randn(n)

    def process(self, x):
        n = len(x)
        # Smoothly move the effect amount toward the hand tracker's target.
        ramp = self.wet + np.sign(self.target - self.wet) * self.fade_step * np.arange(1, n + 1)
        w = np.clip(ramp, min(self.wet, self.target), max(self.wet, self.target))
        self.wet = float(w[-1])
        if self.wet == 0.0 and self.target == 0.0:
            return x  # effect fully off: pass the voice straight through

        car = self._carrier(n)
        voc = np.zeros(n)
        for i, sos in enumerate(self.bands):
            m, self.zi_mod[i] = sig.sosfilt(sos, x, zi=self.zi_mod[i])
            env, self.zi_env[i] = sig.lfilter(self.env_b, self.env_a, np.abs(m), zi=self.zi_env[i])
            c, self.zi_car[i] = sig.sosfilt(sos, car, zi=self.zi_car[i])
            voc += self.band_gain[i] * c * env
        hiss, self.zi_hiss = sig.sosfilt(self.hiss_sos, x, zi=self.zi_hiss)

        wet_sig = self.makeup * voc + 0.6 * hiss
        return (1.0 - w) * x + w * wet_sig


# ---------------------------------------------------------------- hand tracking

FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (fingertip, middle joint) landmark ids


def count_open_fingers(pts):
    """A finger is 'open' if its tip is clearly farther from the wrist than its middle joint."""
    wrist = pts[0]
    return sum(np.linalg.norm(pts[tip] - wrist) > 1.15 * np.linalg.norm(pts[pip] - wrist)
               for tip, pip in FINGERS)


# ---------------------------------------------------------------- audio devices

def find_device(spec, kind):
    """Accept a device number or part of its name."""
    if spec is None:
        return None
    if spec.isdigit():
        return int(spec)
    for i, d in enumerate(sd.query_devices()):
        if spec.lower() in d["name"].lower() and d[f"max_{kind}_channels"] > 0:
            return i
    sys.exit(f"No {kind} device matching '{spec}'. Run with --list to see them.")


def wasapi_twin(idx, kind):
    """Windows lists each device several times; the WASAPI copy has the lowest delay."""
    apis = sd.query_hostapis()
    wasapi = next((i for i, h in enumerate(apis) if "WASAPI" in h["name"]), None)
    if wasapi is None:
        return idx
    name = sd.query_devices(idx)["name"][:20]
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == wasapi and d[f"max_{kind}_channels"] > 0 and d["name"].startswith(name):
            return i
    return idx


def open_stream(args, callback):
    in_dev = find_device(args.input, "input")
    out_dev = find_device(args.output, "output")
    in_dev = sd.default.device[0] if in_dev is None else in_dev
    out_dev = sd.default.device[1] if out_dev is None else out_dev
    in_ch = args.channel + 1

    for i, o in [(wasapi_twin(in_dev, "input"), wasapi_twin(out_dev, "output")), (in_dev, out_dev)]:
        sr = int(sd.query_devices(o)["default_samplerate"])
        try:
            stream = sd.Stream(device=(i, o), samplerate=sr, blocksize=BLOCK, channels=(in_ch, 2),
                               dtype="float32", latency="low", callback=callback(sr))
            print(f"Mic:    {sd.query_devices(i)['name']}  (channel {args.channel + 1})")
            print(f"Output: {sd.query_devices(o)['name']}  @ {sr} Hz")
            return stream
        except Exception as e:  # e.g. sample-rate mismatch on WASAPI -> fall back
            print(f"(couldn't open {i}/{o}: {e}; trying fallback)")
    sys.exit("Couldn't open the audio devices. Try --list and pick --input / --output.")


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true")
    p.add_argument("--input")
    p.add_argument("--output")
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--camera", type=int, default=0)
    args = p.parse_args()

    if args.list:
        print(sd.query_devices())
        return

    state = {}

    def make_callback(sr):
        state["voc"] = Vocoder(sr)

        def callback(indata, outdata, frames, time, status):
            x = indata[:, args.channel].astype(np.float64)
            y = state["voc"].process(x)
            outdata[:] = np.tanh(y)[:, None]  # tanh = gentle limiter so it never clips harshly
        return callback

    stream = open_stream(args, make_callback)
    voc = state["voc"]

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit(f"Couldn't open webcam {args.camera}. Try --camera 1.")

    draw = mp.solutions.drawing_utils
    is_open = False
    with stream, mp.solutions.hands.Hands(max_num_hands=1, model_complexity=0,
                                          min_detection_confidence=0.6,
                                          min_tracking_confidence=0.5) as hands:
        print("Running. Open your hand to vocode, close it to stop. Press q in the camera window to quit.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror, so it feels like a mirror
            h, w = frame.shape[:2]
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            n_open = 0
            if res.multi_hand_landmarks:
                hand = res.multi_hand_landmarks[0]
                pts = np.array([[lm.x * w, lm.y * h] for lm in hand.landmark])
                n_open = count_open_fingers(pts)
                draw.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)

            # Hysteresis: needs 3+ fingers to turn on, 1 or fewer to turn off (no flicker).
            if n_open >= 3:
                is_open = True
            elif n_open <= 1:
                is_open = False
            voc.target = 1.0 if is_open else 0.0

            color = (0, 220, 120) if is_open else (80, 80, 255)
            label = f"VOCODER ON ({voc.chord})" if is_open else "dry voice"
            cv2.putText(frame, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.rectangle(frame, (20, 60), (20 + int(300 * voc.wet), 80), color, -1)
            cv2.rectangle(frame, (20, 60), (320, 80), (200, 200, 200), 1)
            cv2.putText(frame, "1: Dm9   2: Gm9   q: quit", (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
            cv2.imshow("Hand Vocoder", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("1"):
                voc.set_chord("Dm9")
            if key == ord("2"):
                voc.set_chord("Gm9")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
