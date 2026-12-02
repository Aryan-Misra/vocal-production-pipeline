"""Chords under the intro (0-28.4 s) from separated stems: per half bar (147 BPM, 2-bar blocks at
1.73 + n*3.2653), bass by pYIN, per-stem CQT pitch-class strengths (3 bins/semitone, centre bin), and the 3rd pairs."""
import json, numpy as np, librosa
B = "audio/stems/beat"; sr = 22050
N = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]; nm = lambda p: f"{N[p % 12]}{p // 12 - 1}"
st = {k: librosa.load(f"{B}_{k}.mp3", sr=sr, duration=30)[0] for k in ["bass", "piano", "synthesizer", "guitar"]}
for k, v in st.items(): print(f"{k:12s} level per 2 s:", [round(float(20 * np.log10(np.sqrt(np.mean(v[int(s * sr):int((s + 2) * sr)] ** 2)) + 1e-9))) for s in range(0, 30, 2)])
CQ = {k: np.abs(librosa.cqt(st[k], sr=sr, hop_length=512, fmin=librosa.note_to_hz("C2"), n_bins=144, bins_per_octave=36)) for k in ["piano", "synthesizer", "guitar"]}
tc = np.arange(CQ["piano"].shape[1]) * 512 / sr
bar = 4 * 60 / 147; t0 = 102.95 - 31 * 2 * bar
print(f"block grid: {t0:.3f} + n*{2 * bar:.4f}")
edges = [0.0] + [t0 + k * bar for k in range(0, 8 * 2 + 2) if t0 + k * bar < 28.5] + [28.4]
def bass(a, b):
    f0, vo, _ = librosa.pyin(st["bass"][int(a * sr):int(b * sr)], fmin=30, fmax=250, sr=sr, hop_length=256)
    m = librosa.hz_to_midi(f0[vo]); return (int(round(np.median(m))), len(m)) if len(m) > 5 else (None, 0)
for a, b in zip(edges, edges[1:]):
    if b - a < 0.3: continue
    bp, nb = bass(a, b); line = f"{a:6.2f}-{b:6.2f} bass {nm(bp) if bp else '-':4s}"
    for k in CQ:
        w = (tc >= a + 0.05) & (tc < b - 0.05); v = CQ[k][:, w].mean(1).reshape(-1, 3)[:, 1]
        pc = np.array([v[i::12].sum() for i in range(12)]); lv = 20 * np.log10(pc.max() + 1e-9); pc = pc / (pc.max() + 1e-12)
        line += f" | {k[:5]}({lv:.0f}dB) " + " ".join(N[i] + f"{pc[i]:.1f}" for i in np.argsort(-pc)[:5]) + f" [Eb/E {pc[3]:.1f}/{pc[4]:.1f} Ab/A {pc[8]:.1f}/{pc[9]:.1f} Bb/B {pc[10]:.1f}/{pc[11]:.1f}]"
    print(line)
