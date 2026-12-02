"""Gentle cleanup of one take (mono; L=R in the source):
 1. rumble high-pass 75 Hz (4th-order Butterworth, zero-phase): the takes have handling/room rumble < 80 Hz at voice level.
    Lowest sung note is G3 = 196 Hz, untouched.
 2. stationary spectral noise reduction, max 14 dB, gains smoothed across time (60 ms) and frequency (5 bins) so it
    cannot 'bubble' (musical noise); noise profile = quietest 10% of frames inside the take's own clip.
 3. between-line gate: where the take is near its own noise floor for >= 120 ms, a further -12 dB (40 ms ramps).
Prints sanity numbers: noise drop in quiet frames, level change in sung frames (must be ~0 dB)."""
import sys, numpy as np, soundfile as sf, librosa
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import uniform_filter1d, uniform_filter
SR = 48000; k = int(sys.argv[1])
x, _ = sf.read(f"audio/take_{k}.wav", always_2d=True); x = x.mean(1)
live = np.abs(x) > 1e-7; liveS = uniform_filter1d(live.astype(float), 2400) > 0.5          # inside the user's clips
y = sosfiltfilt(butter(4, 75, "hp", fs=SR, output="sos"), x)
N, HOP = 2048, 512
X = librosa.stft(y, n_fft=N, hop_length=HOP); M = np.abs(X)
fl = liveS[::HOP][:M.shape[1]]; fl = np.r_[fl, np.zeros(M.shape[1] - len(fl), bool)]
e = 10 * np.log10((M ** 2).mean(0) + 1e-20)
q = fl & (e < np.percentile(e[fl], 10))
noise = np.median(M[:, q], axis=1, keepdims=True) * 1.0
snr = (M ** 2) / (2.0 * noise ** 2 + 1e-20)                    # 2x noise power = over-subtraction margin
g = np.clip(1 - 1 / np.maximum(snr, 1e-9), 0, 1) ** 0.5
gmin = 10 ** (-14 / 20); g = np.maximum(g, gmin)
g = uniform_filter(g, size=(5, int(0.06 * SR / HOP)))          # smooth in freq + time -> no musical noise
Y = librosa.istft(X * g, hop_length=HOP, n_fft=N, length=len(y))
# gate between lines
h = int(0.01 * SR); lev = 10 * np.log10(uniform_filter1d(Y ** 2, 2 * h) + 1e-20)
nf = np.percentile(lev[liveS], 10); quiet = lev < nf + 8
qr = uniform_filter1d(quiet.astype(float), int(0.12 * SR)) > 0.999     # quiet for >= 120 ms
gg = np.where(qr, 10 ** (-12 / 20), 1.0); gg = uniform_filter1d(uniform_filter1d(gg, int(0.04 * SR)), int(0.04 * SR))
Y = Y * gg; Y[~live] = 0.0
np.save(f"d{k}.npy", Y.astype(np.float32))
def lv(s, m): return 10 * np.log10(np.mean(s[m] ** 2) + 1e-20)
eo = 10 * np.log10(uniform_filter1d(x ** 2, 2 * h) + 1e-20); sung = liveS & (eo > np.percentile(eo[liveS], 60)); qm = liveS & (eo < np.percentile(eo[liveS], 15))
xb = sosfiltfilt(butter(4, [150, 8000], "bp", fs=SR, output="sos"), x); Yb = sosfiltfilt(butter(4, [150, 8000], "bp", fs=SR, output="sos"), Y)
print(f"take {k}: quiet frames {lv(x, qm):.1f} -> {lv(Y, qm):.1f} dB ({lv(Y, qm)-lv(x, qm):+.1f}) | sung frames 150-8k Hz {lv(xb, sung)-lv(xb,sung):.1f}->{lv(Yb, sung)-lv(xb, sung):+.2f} dB | gated share of clip {np.mean(qr[liveS])*100:.0f}%")
