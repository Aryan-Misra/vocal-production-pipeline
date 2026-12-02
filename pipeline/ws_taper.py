"""Final word of the section (last note 130.9-131.445): the reference part tapers ~6 dB over its
last 200 ms, the takes hold flat then stop (line end +135 ms at -10 dB, on time at -20/-30). Copy the reference part's
loudness shape onto the take's last note, relative to each one's own held level (median of the note's first 55%),
ATTENUATE ONLY, max -8 dB, 30 ms smoothing, up to the reference part's -15 dB stop (the trim after it is ws_time's).
Runs in place on t{k}.npy after ws_time.  usage: ws_taper.py <take>"""
import json, sys, numpy as np, soundfile as sf
from scipy.ndimage import uniform_filter1d
k = int(sys.argv[1]); part = (k - 1) // 2; SR = 48000; FR = 0.005
H = json.load(open("harmony.json"))["voices"][str(part)]; n = H[-1]; a, e_ = n["t"], n["t"] + n["d"]
reference = sf.read("audio/ref - " + ["H1 (top)", "H2", "H3", "H4 (low)"][part] + ".wav", always_2d=True)[0].mean(1)
y = np.load(f"t{k}.npy").astype(np.float64)
def env(s): return 10 * np.log10(uniform_filter1d(s ** 2, int(0.01 * SR))[::int(FR * SR)] + 1e-14)
EV, EY = env(reference), env(y); i0, i1 = int(a / FR), int((e_ + 0.3) / FR)
ev, ey = EV[i0:i1], EY[i0:i1]; nb = int(0.55 * n["d"] / FR)
ev = ev - np.median(ev[:nb]); ey = ey - np.median(ey[:nb])
stop = np.flatnonzero(ev > -15)[-1]                          # approved part's -15 dB stop (relative to its held level)
g = np.minimum(0, ev - ey); g[:nb] = 0; g[stop + 1:] = g[stop]   # after the stop: hold the last gain (ws_time already trimmed)
g = np.clip(uniform_filter1d(g, 6), -8, 0)
tt = np.arange(i0 * int(FR * SR), min(len(y), i1 * int(FR * SR))); gs = np.interp(tt / SR, (i0 + np.arange(len(g))) * FR, g)
y[tt] *= 10 ** (gs / 20); np.save(f"t{k}.npy", y.astype(np.float32))
print(f"take {k}: last-note taper max {g.min():.1f} dB, from {a + nb * FR:.2f} s, approved-part stop {a + stop * FR:.3f} s")
