"""Checks on a tuned take (same timing as its untuned input t{k}, so no time map is needed):
 1 held-note pitch vs target (pYIN, held frames)     2 ADDED jumps: applied correction (tuned - untuned pitch at the same
 moment) changing > 25 c within 20 ms inside a note, vs the Praat-identity floor (i{k})    3 natural movement (std on held
 frames) untuned vs tuned.  usage: ws_check.py <take> [tuned prefix, default f]"""
import json, sys, numpy as np, librosa
k = int(sys.argv[1]); pre = sys.argv[2] if len(sys.argv) > 2 else "f"; part = (k - 1) // 2; FR = 0.005
H = json.load(open("harmony.json"))["voices"][str(part)]
TG = {round(r["t"], 2): r["target"] for r in json.load(open(f"f{k}_notes.json")) if "target" in r}
SLD = {round(r["t"], 2) for r in json.load(open(f"f{k}_notes.json")) if r.get("status", "").startswith("slide")}
SECS = [(104.5, 132.4)]
def track(p):
    x = np.load(p).astype(np.float64); T, M, E = [], [], []
    for a, b in SECS:
        s = librosa.resample(x[int(a * 48000):int(b * 48000)], orig_sr=48000, target_sr=16000)
        f0, vo, _ = librosa.pyin(s, fmin=80, fmax=700, sr=16000, hop_length=80, frame_length=1024)
        e = librosa.amplitude_to_db(librosa.feature.rms(y=s, hop_length=80, frame_length=1024)[0], ref=1.0)[:len(f0)]
        T.append(a + np.arange(len(f0)) * FR); M.append(np.where(vo, librosa.hz_to_midi(np.where(np.isnan(f0), 1, f0)), np.nan)); E.append(e)
    return np.concatenate(T), np.concatenate(M), np.concatenate(E)
t, mu, eu = track(f"t{k}.npy"); _, mt, et = track(f"{pre}{k}.npy"); _, mi, _ = track(f"i{k}.npy")
errs, bad, sdu, sdt, jumps, jf, oj, ojf = [], [], [], [], [], [], [], []
for n in H:
    tg = TG.get(round(n["t"], 2), n["pitch"]); fr = (t >= n["t"]) & (t < n["t"] + n["d"])
    if round(n["t"], 2) in SLD: continue                      # slide notes: kept as sung (judged by the jump checks of their neighbours)
    sl = np.abs(np.gradient(np.nan_to_num(mt))) / FR
    w = fr & ~np.isnan(mt) & (sl < 8) & (np.abs(mt - tg) < 4.5)
    if w.sum() >= 8:
        w &= et >= et[w].max() - 10
        if w.sum() >= 8:
            wb = w & (t >= n["t"] + 0.25 * n["d"]) & (t < n["t"] + 0.9 * n["d"]); cw = np.median(mt[w])
            if wb.sum() >= 6 and abs(np.median(mt[wb]) - cw) > 0.75: cw = np.median(mt[wb])
            d = (cw - tg) * 100; errs.append(abs(d))
            if abs(d) > 25: bad.append(f"{n['span']} {n['lyric']}@{n['t']:.2f}({d:+.0f})")
            wu = w & ~np.isnan(mu)
            if wu.sum() >= 8: sdu.append(np.std(mu[wu]) * 100); sdt.append(np.std(mt[wu]) * 100)
    # same conditions as the approved br_bends.py: loud, near the note, untuned voice steadily voiced (< 20 st/s over 40 ms)
    mf = np.nan_to_num(mu, nan=-99); steady = np.r_[np.zeros(4), np.abs(mf[8:] - mf[:-8]) / 0.04, np.zeros(4)] < 20
    body = fr & (t >= n["t"] + 0.02) & (t < n["t"] + n["d"] - 0.02) & (eu > eu[fr].max() - 10 if fr.any() else False) & steady & (np.abs(mu - tg) < 3.5)
    for arr, out in ((mt, jumps), (mi, jf)):
        c = np.where(body, arr - mu, np.nan); d = np.abs(c[4:] - c[:-4]) * 100; d = d[~np.isnan(d)]
        if len(d) and n["d"] >= 0.08: out.append((d.max(), f"{n['span']} {n['lyric']}@{n['t']:.2f}"))
    # OUTPUT jumps that the untuned voice does not have: |pitch change over 20 ms| tuned minus untuned > 25 c
    for arr, out in ((mt, oj), (mi, ojf)):
        w2 = fr & (eu > eu[fr].max() - 10 if fr.any() else False)
        du = np.abs(mu[4:] - mu[:-4]); dt = np.abs(arr[4:] - arr[:-4]); x_ = (dt - du)[w2[4:]] * 100; x_ = x_[~np.isnan(x_)]
        if len(x_): out.append((x_.max(), f"{n['span']} {n['lyric']}@{n['t']:.2f}"))
errs = np.array(errs); J = np.array([j[0] for j in jumps]); JF = np.array([j[0] for j in jf])
print(f"take {k} (H{part+1}) [{pre}]: held notes {len(errs)}: median {np.median(errs):.0f} c, >25 c {np.mean(errs>25)*100:.0f}%, worst {errs.max():.0f} c | {' '.join(bad)}")
print(f"   added jumps (>25 c/20 ms): {np.sum(J>25)}/{len(J)} notes  vs Praat-identity floor {np.sum(JF>25)}/{len(JF)} | median worst change {np.median(J):.0f} c (floor {np.median(JF):.0f}) | " + " ".join(f"{s}({v:.0f})" for v, s in jumps if v > 25 and v > dict((s_, v_) for v_, s_ in jf).get(s, 0) + 10))
O = np.array([j[0] for j in oj]); OF = np.array([j[0] for j in ojf])
print(f"   output pitch jumps not in the original voice (>25 c/20 ms): {np.sum(O>25)}/{len(O)} notes vs Praat-identity floor {np.sum(OF>25)}/{len(OF)} | " + " ".join(f"{s}({v:.0f})" for v, s in oj if v > 25))
print(f"   natural movement on held notes: untuned {np.median(sdu):.0f} c, tuned {np.median(sdt):.0f} c")
