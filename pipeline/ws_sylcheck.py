"""Every note's level after the TIMING step (t, incl. fades/tail trims/taper) vs the cleaned take (d) at the same SOURCE moment
(piece offsets from t{k}.json), and the tuned file (f) vs t. Rule #50/#16: no syllable > 3 dB quieter, except inside the
deliberate line-end tails (after the reference's -15 dB stop) and the final taper. usage: ws_sylcheck.py <take>"""
import json, sys, numpy as np
k = int(sys.argv[1]); part = (k - 1) // 2; SR = 48000
H = json.load(open("harmony.json"))["voices"][str(part)]; P = sorted(json.load(open(f"t{k}.json"))["pieces"])
d = np.load(f"d{k}.npy").astype(float); t = np.load(f"t{k}.npy").astype(float); f = np.load(f"f{k}.npy").astype(float)
def off(x): return [o for c, o in P if c <= x][-1] if any(c <= x for c, o in P) else 0.0
def lv(y, a, b): return 10 * np.log10(np.mean(y[int(a * SR):int(b * SR)] ** 2) + 1e-14)
rt, rf = [], []
for i, n in enumerate(H):
    a, b = n["t"] + 0.02, n["t"] + n["d"] - 0.02
    if b - a < 0.01: continue
    last = i == len(H) - 1 or H[i + 1]["span"] != n["span"]
    if last: b = n["t"] + 0.6 * n["d"]                       # line-final notes: body only (tails are trimmed on purpose)
    o = off(a); dt = lv(t, a, b) - lv(d, a + o, b + o); df = lv(f, a, b) - lv(t, a, b)
    if dt < -3: rt.append(f"{n['t']:.2f}({dt:.1f})")
    if df < -3: rf.append(f"{n['t']:.2f}({df:.1f})")
print(f"take {k}: notes > 3 dB quieter after timing: {rt or 'none'} | after tuning: {rf or 'none'}")
