"""Timing of one cleaned take - NO time-stretching (log #29):
 - each WORD (or group of words) is moved as a whole block onto the lead's timing; a cut is only made where the take is in
   a real gap (unvoiced + >= 22 dB below the line peak) for the whole stretch the cut skips/repeats. Where the voice is
   continuous (legato), the words stay joined and move together (median offset). 10 ms crossfade at every cut.
 - endings: wherever the reference part stops - inside lines and at line ends - a take that keeps
   sounding > 30 ms longer gets a short cosine fade at the reference stop (60 ms inside lines, 90 ms at line ends).
   A fade is skipped if the next word would be touched (never silence a syllable).
usage: ws_time.py <take>"""
import json, sys, numpy as np, soundfile as sf
from scipy.ndimage import uniform_filter1d
k = int(sys.argv[1]); part = (k - 1) // 2; SR = 48000; FR = 0.005
H = json.load(open("harmony.json"))["voices"][str(part)]; L = json.load(open("lead.json"))
A = json.load(open(f"al{k}.json")); P = np.load(f"p{k}.npz"); pt, pm = P["t"], P["m"]
x = np.load(f"d{k}.npy").astype(np.float64)
reference, _ = sf.read("audio/ref - " + ["H1 (top)", "H2", "H3", "H4 (low)"][part] + ".wav", always_2d=True); reference = reference.mean(1)
def env(s): return 10 * np.log10(uniform_filter1d(s ** 2, int(0.01 * SR))[::int(FR * SR)] + 1e-14)
EX = env(x); EV = env(reference)
voiced = np.zeros(len(EX), bool); ii = np.round(pt / FR).astype(int); ok = ii < len(voiced); voiced[ii[ok]] = ~np.isnan(pm[ok])
voiced = uniform_filter1d(voiced.astype(float), 3) > 0.01        # 15 ms safety
# word offsets
woff = {}
for a, b in zip(A["lead"], A["reference"]):
    if a["lyric"] == "-": continue
    woff[a["i"]] = (a["take_on"] + b["take_on"]) / 2 - a["ref_on"] if abs(a["take_on"] - b["take_on"]) < 0.04 else np.nan
rep = []; cuts_all = []; segs_all = []
spans = list(L.keys())
for li, sp in enumerate(spans):
    idx = [i for i, n in enumerate(H) if n["span"] == sp]
    words = []                                        # (start note idx, end time)
    for i in idx:
        if H[i]["lyric"] != "-" or not words: words.append([i, H[i]["t"] + H[i]["d"]])
        else: words[-1][1] = H[i]["t"] + H[i]["d"]
    lo = np.array([woff.get(w[0], np.nan) for w in words]); lmed = np.nanmedian(lo) if np.any(~np.isnan(lo)) else 0.0
    pk = EX[int(H[idx[0]]["t"] / FR):int(words[-1][1] / FR)].max()
    def gapcut(j, oA, oB):                           # best cut between word j-1 and j, or None
        best = None
        for c in np.arange(words[j - 1][1] - 0.06, H[words[j][0]]["t"] + 0.03, FR):
            r0, r1 = c + min(oA, oB) - 0.01, c + max(oA, oB) + 0.01
            fr = slice(int(r0 / FR), int(r1 / FR) + 1)
            e = EX[fr] - pk
            if (not voiced[fr].any() and e.max() < -22) or e.max() < -32:
                if best is None or e.max() < best[1]: best = (c, e.max())
        return best
    groups = [[j] for j in range(len(words))]
    def goff(g):
        v = lo[g]; v = v[~np.isnan(v)]; o = float(np.median(v)) if len(v) else lmed
        o = float(np.clip(o, -0.15, 0.15)); return 0.0 if abs(o) < 0.008 else o
    while True:
        bad = None
        for gi in range(1, len(groups)):
            if abs(goff(groups[gi]) - goff(groups[gi - 1])) < 0.004: bad = gi; break      # same offset: no cut needed
            if gapcut(groups[gi][0], goff(groups[gi - 1]), goff(groups[gi])) is None: bad = gi; break
        if bad is None: break
        groups[bad - 1] += groups.pop(bad)
    segs = []
    for gi, g in enumerate(groups):
        c0 = None if gi == 0 else gapcut(g[0], goff(groups[gi - 1]), goff(g))[0]
        segs.append((c0, goff(g), [H[words[j][0]]["lyric"] for j in g]))
    segs_all.append((sp, segs))
    rep.append(f"{sp}: " + " | ".join(f"{' '.join(w)} {o*1000:+.0f}" for _, o, w in segs))
# line cut points: middle of the gap between lines
bounds = []; BCUT = []
for li, sp in enumerate(spans):
    a = L[sp][0]["t"]; b = L[sp][-1]["end"]
    s0 = (L[spans[li - 1]][-1]["end"] + a) / 2 if li and L[spans[li - 1]][-1]["end"] < a and a - L[spans[li-1]][-1]["end"] < 6 else a - 0.6
    if li and a - L[spans[li - 1]][-1]["end"] < 0.15:      # lines that touch (e.g. L6|L7): cut at the take's own
        oA, oB = segs_all[li - 1][1][-1][1], segs_all[li][1][0][1]   # quietest point there, quiet at BOTH source offsets
        cs = np.arange(a - 0.15, a + 0.05, FR)
        sc = [max(EX[int((c + oA) / FR)], EX[int((c + oB) / FR)]) for c in cs]; s0 = float(cs[int(np.argmin(sc))])
        BCUT.append(f"{sp} cut {s0:.3f} ({min(sc) - EX[int(a / FR) - 200:int(a / FR) + 200].max():.0f} dB re local peak)")
    bounds.append(s0)
# build piecewise source map: list of (out_start, offset)
pieces = []
for li, (sp, segs) in enumerate(segs_all):
    for si, (c0, o, w) in enumerate(segs): pieces.append((bounds[li] if si == 0 else c0, o))
pieces.sort()
y = x.copy(); xf = int(0.01 * SR)
for pi, (c, o) in enumerate(pieces):
    e = pieces[pi + 1][0] if pi + 1 < len(pieces) else L[spans[-1]][-1]["end"] + 0.8
    i0, i1, sh = int(c * SR), int(e * SR), int(round(o * SR))
    seg = x[i0 + sh:i1 + sh].copy()
    if pi: seg[:xf] = seg[:xf] * np.linspace(0, 1, xf) + y[i0:i0 + xf] * np.linspace(1, 0, xf)
    y[i0:i1] = seg
# ---- endings: fade where the reference part stops and the take hangs on
EY = env(y); fades = []
TOUCH = {sp: [n for n in H if n["span"] == spans[i + 1]][0] for i, sp in enumerate(spans[:-1])
         if L[spans[i + 1]][0]["t"] - L[sp][-1]["end"] < 0.15}      # lines that touch: their join is a word stop, not a line end
for sp in spans:
    ns = [n for n in H if n["span"] == sp] + ([TOUCH[sp]] if sp in TOUCH else []); pv = EV[int(ns[0]["t"] / FR):int(ns[-1]["t"] + ns[-1]["d"]) // 1 * 0 + int((ns[-1]["t"] + ns[-1]["d"]) / FR)].max()
    py_ = EY[int(ns[0]["t"] / FR):int((ns[-1]["t"] + ns[-1]["d"]) / FR)].max()
    for j in range(len(ns) - (1 if sp in TOUCH else 0)):
        last = j == len(ns) - 1
        if not last and ns[j + 1]["lyric"] == "-": continue
        a = ns[j]["t"]; b = (ns[j + 1]["t"] + 0.02) if not last else min([ns[j]["t"] + ns[j]["d"] + 0.45] + [L[q][0]["t"] - 0.15 for q in L if L[q][0]["t"] > ns[j]["t"] + ns[j]["d"] - 0.01])
        sv = EV[int(a / FR):int(b / FR)] - pv
        if not last and sv.min() > -20: continue        # reference voice continuous here: no stop
        kv = int(np.argmin(sv)) if not last else len(sv) - 1; onv = np.where(sv[:kv + 1] > -15)[0]
        if not len(onv): continue
        tv = a + onv[-1] * FR
        sy = EY[int(a / FR):int(b / FR)] - py_; ky = int(np.argmin(sy)) if not last else len(sy) - 1; ony = np.where(sy[:ky + 1] > -15)[0]
        ty = a + ony[-1] * FR if len(ony) else a
        if ty - tv > 0.03:
            fl = 0.09 if last else 0.06; f0_, f1_ = tv - fl / 3, tv + 2 * fl / 3
            if last: continue                                  # line ends: tail shaping below
            # the take's own dip before the next word: fade from the reference stop down into that dip (never past it)
            w0, w1 = int(tv / FR), int((ns[j + 1]["t"] + 0.03) / FR); sd = EY[w0:w1] - py_
            if len(sd) < 3: continue
            kd = int(np.argmin(sd)); td = tv + kd * FR
            if sd[kd] > -10 or td - tv < 0.025: fades.append(f"{sp} {ns[j]['t']:.2f} {1000*(ty-tv):+.0f} ms kept (voice continuous into next word)"); continue
            # gain curve: 1 -> -20 dB (cosine, from the reference stop) -> held -> back to 1 at the take's own dip minimum
            i0 = int((tv - 0.01) * SR); i2 = int(td * SR); i1 = min(int((tv + 0.04) * SR), i2 - int(0.012 * SR))
            if i1 - i0 < int(0.02 * SR): fades.append(f"{sp} {ns[j]['t']:.2f} {1000*(ty-tv):+.0f} ms kept (gap too short)"); continue
            gmin = 0.1; g = np.ones(i2 - i0); n1 = i1 - i0
            g[:n1] = gmin + (1 - gmin) * 0.5 * (1 + np.cos(np.linspace(0, np.pi, n1))); g[n1:] = gmin
            r = int(0.012 * SR); g[-r:] = np.linspace(gmin, 1, r)
            y[i0:i2] *= g
            fades.append(f"{sp} {ns[j]['t']:.2f} {1000*(ty-tv):+.0f} ms -> faded")
# ---- line-end tails: after the reference part's -15 dB stop, the take may not be (relatively) louder than the reference tail (attenuate only)
for sp in spans:
    if sp in TOUCH: continue                                   # handled as a word stop above
    ns = [n for n in H if n["span"] == sp]; e_ = ns[-1]["t"] + ns[-1]["d"]
    b = min([e_ + 0.45] + [L[q][0]["t"] - 0.15 for q in L if L[q][0]["t"] > e_ - 0.01]); a = ns[-1]["t"]
    EY = env(y); pv = EV[int(ns[0]["t"] / FR):int(e_ / FR)].max(); py_ = EY[int(ns[0]["t"] / FR):int(e_ / FR)].max()
    sv = EV[int(a / FR):int(b / FR)] - pv; onv = np.where(sv > -15)[0]
    if not len(onv): continue
    i0 = onv[-1]                       # only AFTER the reference part's -15 dB stop: the last syllable itself is never turned down (log #16)
    ev = sv[i0:]; ey = EY[int(a / FR) + i0:int(a / FR) + i0 + len(ev)] - py_
    g = np.minimum(0, ev - ey); cap = np.full(len(g), -40.0); cap[:max(0, onv[-1] - i0)] = -6.0     # body of the last note: max -6 dB
    g = np.maximum(g, cap); g[:4] *= np.linspace(0, 1, 4)          # 20 ms ramp-in
    g = uniform_filter1d(g, 6)
    t0 = a + i0 * FR; tt = np.arange(int(t0 * SR), int(b * SR)); gs = np.interp(tt / SR, t0 + np.arange(len(g)) * FR, g)
    if gs.min() < -1: fades.append(f"{sp} tail trimmed (max {gs.min():.0f} dB)")
    y[tt] *= 10 ** (gs / 20)
np.save(f"t{k}.npy", y.astype(np.float32)); json.dump(dict(pieces=pieces, segs=[(s, [(c, o, w) for c, o, w in sg]) for s, sg in segs_all], fades=fades), open(f"t{k}.json", "w"), indent=1)
print(f"take {k} (H{part+1}) moves (ms, + = take was late; words joined where the voice is continuous):")
print("  " + "\n  ".join(rep)); print("  endings:", "; ".join(fades) if fades else "none needed"); print("  line cuts:", BCUT)
