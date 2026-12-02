"""DTW-align a cleaned take to (a) the lead and (b) the reference part of the same harmony (same timing as the lead),
per section. Gives the take time of every note onset. usage: ws_align.py <take 1-8>"""
import json, sys, numpy as np, soundfile as sf, librosa, pyworld as pw
k = int(sys.argv[1]); part = (k - 1) // 2; PRE = sys.argv[2] if len(sys.argv) > 2 else "d"
SR, HOP = 16000, 160; FR = HOP / SR
SECS = {"L": (104.5, 132.4)}
V4 = "audio/ref - " + ["H1 (top)", "H2", "H3", "H4 (low)"][part] + ".wav"
LEAD = "../lead.wav"
notes = json.load(open("harmony.json"))["voices"][str(part)]
def load(p, a, b):
    if p.endswith(".npy"): y = np.load(p).astype(np.float64); sr = 48000
    else: y, sr = sf.read(p, dtype="float64", always_2d=True); y = y.mean(1)
    return librosa.resample(y[int(a * sr):int(b * sr)], orig_sr=sr, target_sr=SR)
def feats(y, usep):
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=14, hop_length=HOP, n_fft=512)[1:]
    m = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-9)
    e = librosa.amplitude_to_db(librosa.feature.rms(y=y, hop_length=HOP, frame_length=512)[0], ref=np.max); e = np.clip(e, -50, 0) / 10
    f0, _ = pw.harvest(np.ascontiguousarray(y), SR, f0_floor=70, f0_ceil=800, frame_period=FR * 1000)
    p = np.where(f0 > 0, 12 * np.log2(np.maximum(f0, 1) / 220), np.nan); p = np.nan_to_num(p - np.nanmedian(p), nan=-3.0)
    n = min(m.shape[1], len(e), len(p)); return np.vstack([m[:, :n], 2 * e[None, :n], usep * p[None, :n]])
res = {}
for ref_name, ref_p, usep in (("lead", LEAD, 0.0), ("reference", V4, 1.0)):
    out = []
    for s, (W0, W1) in SECS.items():
        Fr, Ft = feats(load(ref_p, W0, W1), usep), feats(load(f"{PRE}{k}.npy", W0, W1), usep)
        D, wp = librosa.sequence.dtw(Fr, Ft, metric="euclidean", step_sizes_sigma=np.array([[1, 1], [0, 1], [1, 0], [1, 2], [2, 1]]),
                                     weights_add=np.array([0, 0.3, 0.3, 0, 0]), band_rad=0.03)
        wp = wp[::-1]; rt = wp[:, 0] * FR + W0; tt = wp[:, 1] * FR + W0
        ur = np.unique(rt); ut = np.maximum.accumulate(np.array([np.median(tt[rt == r]) for r in ur]))
        for i, n in enumerate(notes):
            if n["span"][0] != s: continue
            out.append(dict(i=i, lyric=n["lyric"], span=n["span"], ref_on=n["t"], take_on=float(np.interp(n["t"], ur, ut)),
                            ref_off=n["t"] + n["d"], take_off=float(np.interp(n["t"] + n["d"], ur, ut))))
    res[ref_name] = out
json.dump(res, open(f"al{k}{"" if PRE == "d" else PRE}.json", "w"), indent=1)
a, b = res["lead"], res["reference"]
agree = [x for x, y in zip(a, b) if x["lyric"] != "-" and abs(x["take_on"] - y["take_on"]) < 0.04]
off = np.array([(x["take_on"] + y["take_on"]) / 2 - x["ref_on"] for x, y in zip(a, b) if x["lyric"] != "-" and abs(x["take_on"] - y["take_on"]) < 0.04])
print(f"take {k} (H{part+1}): {len(agree)}/{sum(x['lyric']!='-' for x in a)} word starts agree between the 2 alignments | offset vs lead ms: median {np.median(off)*1000:+.0f}, |off| median {np.median(np.abs(off))*1000:.0f}, 90% {np.percentile(np.abs(off),90)*1000:.0f}, max {np.abs(off).max()*1000:.0f}")
