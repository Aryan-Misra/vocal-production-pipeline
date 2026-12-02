"""Loudness (BS.1770 integrated, over both sections) = median of the 4 reference parts; doubles get the same level.
Written to out/ with new names (log #46), source format (stereo float32 48k, same length, from 0:00),
then READ BACK and compared sample-for-sample; also checks no syllable got quieter/cut (log #16)."""
import os, time, json, numpy as np, soundfile as sf, pyloudnorm as pyln
SR = 48000; meter = pyln.Meter(SR); DL = "out/"
PN = ["H1 (top)", "H2", "H3", "H4 (low)"]; SEC = [(104.5, 132.4)]
def lufs(y):
    y = np.concatenate([y[int(a * SR):int(b * SR)] for a, b in SEC]); return meter.integrated_loudness(np.c_[y, y])
ref_lufs = [lufs(sf.read(f"audio/ref - {p}.wav", always_2d=True)[0].mean(1)) for p in PN]
target = float(np.median(ref_lufs)); print("reference parts LUFS:", [round(v, 2) for v in ref_lufs], "-> target", round(target, 2))
t0 = time.time(); H = json.load(open("harmony.json"))["voices"]
for k in range(1, 9):
    part = (k - 1) // 2; src = f"audio/take_{k}.wav"; info = sf.info(src)
    x = np.load(f"f{k}.npy").astype(np.float64); g = 10 ** ((target - lufs(x)) / 20); y = x * g
    pk = 20 * np.log10(np.abs(y).max())
    if pk > -1.0: y *= 10 ** ((-1.0 - pk) / 20); pk = -1.0
    p = DL + f"take {k} tuned - {PN[part]}.wav"
    assert not os.path.exists(p) or os.path.getmtime(p) < t0
    sf.write(p, np.c_[y, y].astype(np.float32), SR, subtype=info.subtype)
    back = sf.read(p, always_2d=True)[0]
    ok = os.path.getmtime(p) >= t0 and back.shape[0] == info.frames and np.allclose(back[:, 0], y.astype(np.float32), atol=1e-7)
    # syllables: every note's level in the tuned file vs the timed (untuned) file (same timing) - none may drop > 3 dB
    tt = np.load(f"t{k}.npy").astype(np.float64) * g; drops = []
    for n in H[str(part)]:
        a, b = int((n["t"] + 0.02) * SR), int((n["t"] + n["d"] - 0.02) * SR)
        if b - a < 480: continue
        d = 10 * np.log10(np.mean(y[a:b] ** 2) + 1e-14) - 10 * np.log10(np.mean(tt[a:b] ** 2) + 1e-14)
        if d < -3: drops.append(f"{n['lyric']}@{n['t']:.2f}({d:.1f})")
    print(f"take {k} {PN[part]:9s}: input {lufs(x):6.2f} LUFS, gain {20*np.log10(g):+5.1f} dB -> {lufs(back.mean(1)):6.2f} LUFS, peak {pk:5.1f} dBFS | written+read back OK: {ok} | syllables > 3 dB quieter: {drops or 'none'}")
    if not ok: raise SystemExit("WRITE FAILED " + p)
