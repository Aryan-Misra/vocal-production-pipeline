"""Endings check: every stop of the reference part (between words, >= 20 dB dip) and every line end, at -10/-20/-30 dB
(line ends) / -15 dB (word stops). usage: ws_ends.py <take> <d|t|f>  (cleaned / timed / final)"""
import json, sys, numpy as np, soundfile as sf
from scipy.ndimage import uniform_filter1d
k, st = int(sys.argv[1]), sys.argv[2]; part = (k - 1) // 2; SR = 48000; FR = 0.005
H = json.load(open("harmony.json"))["voices"][str(part)]; L = json.load(open("lead.json"))
y = np.load(f"{st}{k}.npy").astype(np.float64)
reference, _ = sf.read("audio/ref - " + ["H1 (top)", "H2", "H3", "H4 (low)"][part] + ".wav", always_2d=True); reference = reference.mean(1)
def env(s): return 10 * np.log10(uniform_filter1d(s ** 2, int(0.01 * SR))[::int(FR * SR)] + 1e-14)
EV, EY = env(reference), env(y); stops = []; ends = []
def stop(E, a, b, pk, thr, last, near=None):
    s = E[int(a / FR):int(b / FR)] - pk
    if last: kk = len(s) - 1
    elif near is None: kk = int(np.argmin(s))
    else: lo_ = max(0, near - 16); kk = lo_ + int(np.argmin(s[lo_:near + 16]))     # this voice's own dip near the reference dip
    on = np.where(s[:kk + 1] > -thr)[0]
    return a + on[-1] * FR if len(on) else np.nan
for sp in L:
    ns = [n for n in H if n["span"] == sp]; e_ = ns[-1]["t"] + ns[-1]["d"]
    pv = EV[int(ns[0]["t"] / FR):int(e_ / FR)].max(); py_ = EY[int(ns[0]["t"] / FR):int(e_ / FR)].max()
    for j in range(len(ns) - 1):
        if ns[j + 1]["lyric"] == "-": continue
        a, b = ns[j]["t"], ns[j + 1]["t"] + 0.02
        if (EV[int(a / FR):int(b / FR)] - pv).min() > -20: continue
        kv = int(np.argmin(EV[int(a / FR):int(b / FR)])); d = stop(EY, a, b, py_, 15, 0, kv) - stop(EV, a, b, pv, 15, 0)
        if not np.isnan(d): stops.append((sp, f"{ns[j]['t']:.2f}", round(1000 * d)))
    nl = [L[q][0]["t"] for q in L if L[q][0]["t"] > e_ - 0.01]; a, b = ns[-1]["t"], min([e_ + 0.45] + [t_ - 0.15 for t_ in nl])   # log #42
    if nl and min(nl) - L[sp][-1]["end"] < 0.15:              # lines that touch: the stop is the dip before the next line
        b = min(nl) + 0.03; kv = int(np.argmin(EV[int(a / FR):int(b / FR)]))
        ends.append((sp + "(join)", [(lambda d: None if np.isnan(d) else round(1000 * d))(stop(EY, a, b, py_, t, 0, kv) - stop(EV, a, b, pv, t, 0)) for t in (10, 20, 30)])); continue
    ends.append((sp, [(lambda d: None if np.isnan(d) else round(1000 * d))(stop(EY, a, b, py_, t, 1) - stop(EV, a, b, pv, t, 1)) for t in (10, 20, 30)]))
sv = np.array([s[2] for s in stops])
print(f"take {k} [{st}] word stops: {len(sv)}, within 40 ms {np.mean(np.abs(sv)<=40)*100:.0f}%, median |d| {np.median(np.abs(sv)):.0f} ms | off: " + ", ".join(f"{s[0]} '{s[1]}' {s[2]:+d}" for s in stops if abs(s[2]) > 40))
print("   line ends (ms vs reference at -10/-20/-30 dB): " + " ".join(f"{s}{v}" for s, v in ends))
