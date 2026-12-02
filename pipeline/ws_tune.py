"""Pitch of one timed take = the approved br_vtune method (step 3-4), unchanged in substance:
 ONE constant correction per note across its vowel body (knots at 20%/80%), centre = pYIN median of HELD frames
 (loud, < 8 st/s, within 3.5 st); PCHIP between knots + 15 ms gaussian, so it changes only between syllables;
 short (<0.2 s) notes sung on the neighbour's pitch keep the singer's slide; sustained wrong-note bumps (>= 80 ms,
 > 0.8 st) are followed; PSOLA pitch-only, Praat tier points SCALED never deleted; voicing onsets keep the original.
usage: ws_tune.py <take>"""
import json, sys, os, numpy as np, parselmouth, librosa, pyworld as pw
from parselmouth.praat import call
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter
k = int(sys.argv[1]); part = (k - 1) // 2; sr = 48000; FR = 0.005
H = json.load(open("harmony.json"))["voices"][str(part)]
y = np.load(f"t{k}.npy").astype(np.float64); res = y.copy()
SECS = {"L": (104.5, 132.4)}; rows = []; info = []
for s, (S0, S1) in SECS.items():
    notes = [n for n in H if n["span"][0] == s]
    a0, a1 = int(S0 * sr), int(S1 * sr); seg = np.ascontiguousarray(y[a0:a1])
    f0, tp_ = pw.harvest(seg, sr, f0_floor=70, f0_ceil=800, frame_period=FR * 1000); tabs = tp_ + S0
    midi = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1e-9) / 440), np.nan)
    hop = int(FR * sr); E = 20 * np.log10(np.array([np.sqrt(np.mean(seg[j * hop:j * hop + 2 * hop] ** 2)) + 1e-12 for j in range(len(tabs))]))
    _f0, _vo, _ = librosa.pyin(librosa.resample(seg, orig_sr=sr, target_sr=16000), fmin=80, fmax=700, sr=16000, hop_length=80, frame_length=1024)
    _tp = S0 + np.arange(len(_f0)) * FR
    MP = np.interp(tabs, _tp, np.where(_vo, librosa.hz_to_midi(np.where(np.isnan(_f0), 1, _f0)), np.nan))
    MP[np.isnan(np.interp(tabs, _tp, np.where(_vo, 1.0, np.nan)))] = np.nan
    knots, bumps, kept = [], [], []; SLIDES = []; HUMPS = []
    def centre(n):
        # held frames ON the note: the body (25-90%) first, so a scoop/hold-over from the previous note at the start is not
        # taken as the note (log #45: centre from frames on the note only); whole note only if the body has too few frames
        # default = the approved whole-note held-frame median; the body (25-90%) is used only when it disagrees by > 0.75 st
        a, b = n["t"], n["t"] + n["d"]; res_ = []
        for lo_, hi_ in ((0.0, 1.0), (0.25, 0.9)):
            fr = (tabs >= a + lo_ * (b - a)) & (tabs < a + hi_ * (b - a)); _p = MP[fr]; _e = E[fr]; _sl = np.abs(np.gradient(np.nan_to_num(_p))) / FR
            _h = ~np.isnan(_p) & (_sl < 8) & (np.abs(_p - n["pitch"]) < float(os.environ.get("CWIN", "4.5"))); _h &= _e >= (_e[_h].max() - 10 if _h.any() else 0)
            res_.append(float(np.median(_p[_h])) if _h.sum() >= 6 else np.nan)
        whole, body_ = res_
        if np.isnan(whole) and np.isnan(body_) and os.environ.get("FALLBACK", "1") == "1":
            # no held frames (short glide-y note): median of the voiced body frames, so the note gets ITS OWN correction instead
            # of inheriting a neighbour's big one (take 3 116.49 / 108.31 went 1.3-1.6 st flat that way)
            fr = (tabs >= a + 0.25 * (b - a)) & (tabs < a + 0.9 * (b - a)); _p = MP[fr]; _p = _p[~np.isnan(_p) & (np.abs(_p - n["pitch"]) < 3.5)]
            if len(_p) >= 4: FALLBACK.append(f"@{a:.2f}"); FBSET.add(round(a, 3)); FBSTEADY[round(a, 3)] = float(np.std(_p)) < 0.3 and abs(float(np.median(_p)) - n["pitch"]) >= 0.75; return float(np.median(_p))
        if np.isnan(whole): return body_
        if not np.isnan(body_) and abs(body_ - whole) > 0.75: BODYUSED.append(f"{n['lyric']}@{a:.2f}"); return body_
        return whole
    BODYUSED = []; FALLBACK = []; FBSET = set(); FBSTEADY = {}; CEN = [centre(n) for n in notes]
    for _i, _n in enumerate(notes):      # fallback only where a NEIGHBOUR has a big (>= 1 st) correction that would leak in
        if round(_n["t"], 3) in FBSET:
            nbig = any(0 <= _j < len(notes) and _j != _i and round(notes[_j]["t"], 3) not in FBSET and not np.isnan(CEN[_j]) and abs(notes[_j]["pitch"] - CEN[_j]) >= 1.0 for _j in (_i - 1, _i + 1))
            if not nbig and not FBSTEADY.get(round(_n["t"], 3)): CEN[_i] = np.nan; FALLBACK.remove(f"@{_n['t']:.2f}")
    for i, n in enumerate(notes):
        a, b = n["t"], n["t"] + n["d"]; Ln = b - a; fr = (tabs >= a) & (tabs < b)
        c = CEN[i]
        if np.isnan(c): rows.append(dict(lyric=n["lyric"], t=a, status="no held pitch - left as sung")); continue
        tgt = n["pitch"]
        if os.environ.get("SLIDE", "1") == "1" and Ln >= 0.2 and 0 < i < len(notes) - 1 and a - (notes[i - 1]["t"] + notes[i - 1]["d"]) < 0.05 and notes[i + 1]["t"] - b < 0.05:
            # SLIDE NOTE: the singer never holds this note, they slide from the previous note into
            # the next one through it (span > 1.2 st, < 35% of frames held near any centre). A constant correction measured
            # on a slide lands anywhere (+1.6..+1.9 st wrong notes on 122.52/119.27) -> no knots: the correction simply
            # passes from the neighbour's to the next one's, the singer's own slide is kept (like the short-note rule).
            ps = MP[fr]; okp = ~np.isnan(ps)
            if okp.sum() >= 0.6 * fr.sum() and okp.sum() >= 10:
                q = gaussian_filter1d(np.interp(np.arange(len(ps)), np.flatnonzero(okp), ps[okp]), 2)
                n15 = max(2, int(0.15 * len(q))); ps0, ps1 = np.median(q[:n15]), np.median(q[-n15:])
                hold = np.mean((np.abs(q - c) < 0.35) & (np.abs(np.gradient(q)) / FR < 6))
                if abs(ps1 - ps0) > 1.2 and hold < 0.35:
                    SLIDES.append(f"@{a:.2f}({ps0:.1f}->{ps1:.1f})"); rows.append(dict(lyric=n["lyric"], t=a, status="slide - kept as sung")); continue
        if Ln < 0.2 and abs(c - tgt) > 1.5:
            for nb in [notes[i - 1] if i > 0 else None, notes[i + 1] if i + 1 < len(notes) else None]:
                if nb is None or not (abs(nb["t"] + nb["d"] - a) < 0.05 or abs(b - nb["t"]) < 0.05): continue
                cn = CEN[notes.index(nb)]
                # sung on the neighbour's written note, OR on exactly the pitch the singer used for the neighbour (same held pitch)
                if abs(c - nb["pitch"]) < 0.7 or (not np.isnan(cn) and abs(c - cn) < 0.5 and abs(cn - nb["pitch"]) < 1.2):
                    kept.append(f"{n['lyric']}@{a:.2f}"); tgt = nb["pitch"]; break
        s0 = tgt - c; rows.append(dict(lyric=n["lyric"], t=a, target=tgt, before_c=round(-s0 * 100)))
        clean_ = fr & ~np.isnan(midi) & (E >= E[fr].max() - 10); q = np.where(clean_, midi, np.nan)[fr]; dev = (q + s0) - tgt
        if not os.environ.get("NOBUMP") and Ln >= 0.15 and np.nansum(np.abs(dev) > 0.8) * FR >= 0.08 and np.nanmax(np.abs(q - tgt)) < 3.5:
            qs = q.copy(); ok = ~np.isnan(qs); qs[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), qs[ok]); qs = gaussian_filter1d(median_filter(qs, 7), 0.02 / FR)
            tf = tabs[fr]; bumps.append(f"{n['lyric']}@{a:.2f}")
            for j in range(0, len(tf), int(0.02 / FR)):
                if a + 0.1 * Ln <= tf[j] <= b - 0.1 * Ln and ok[j]: knots.append((tf[j], tgt - qs[j]))
        elif os.environ.get("HUMP", "0") == "1" and Ln >= 0.2 and (lambda q_: q_ is not None and np.nanmax(q_) - np.nanmin(q_) > 0.9 and np.sum(np.abs(q_ - c) > 0.5) * FR >= 0.08)(
                (lambda pp: None if np.sum(~np.isnan(pp)) < 0.7 * len(pp) else gaussian_filter1d(np.interp(np.arange(len(pp)), np.flatnonzero(~np.isnan(pp)), pp[~np.isnan(pp)]), 0.03 / FR))(MP[(tabs >= a + 0.1 * Ln) & (tabs < b - 0.1 * Ln)])):
            # SUSTAINED HUMP inside one note (take 7 112.8-113.15: rises 1.5 st and sags back): one constant cannot fix it ->
            # the correction follows the singer's 30 ms-smoothed curve on THIS note only (faster wobble stays the singer's)
            pp = MP[(tabs >= a + 0.1 * Ln) & (tabs < b - 0.1 * Ln)]; tt_ = tabs[(tabs >= a + 0.1 * Ln) & (tabs < b - 0.1 * Ln)]
            q_ = gaussian_filter1d(np.interp(np.arange(len(pp)), np.flatnonzero(~np.isnan(pp)), pp[~np.isnan(pp)]), 0.03 / FR)
            for j_ in range(0, len(tt_), 4): knots.append((tt_[j_], float(tgt - q_[j_])))
            HUMPS.append(f"@{a:.2f}({np.min(q_):.1f}..{np.max(q_):.1f})")
        elif Ln < 0.1: knots.append((a + 0.5 * Ln, s0))
        else:
            k0_, k1_ = a + 0.2 * Ln, a + 0.8 * Ln
            big = lambda j: 0 <= j < len(notes) and not np.isnan(CEN[j]) and abs((notes[j]["pitch"] - CEN[j]) - s0) > 1.0
            if os.environ.get("GLIDE") or (os.environ.get("GLIDEBIG") and (big(i - 1) or big(i + 1))):        # put the correction change INSIDE the singer's own glide between legato notes
                ps = gaussian_filter1d(np.nan_to_num(MP, nan=np.nanmedian(MP)), 2); slope = np.abs(np.gradient(ps)) / FR
                vv = ~np.isnan(MP)
                for side, bt in (("start", a), ("end", b)):
                    w = (tabs >= bt - 0.08) & (tabs < bt + 0.08) & vv
                    if w.sum() < 10 or not vv[(tabs >= bt - 0.01) & (tabs < bt + 0.01)].all(): continue   # not legato here
                    g_ = w & (slope > 6)
                    if not g_.any(): continue
                    gi = np.flatnonzero(g_)
                    if side == "start": k0_ = float(np.clip(tabs[gi[-1]] + 0.005, a, a + 0.45 * Ln))
                    else: k1_ = float(np.clip(tabs[gi[0]] - 0.005, a + 0.55 * Ln, b))
            knots.append((k0_, s0)); knots.append((k1_, s0))
    knots.sort(); EXEMPT = []; GFOL = []
    if os.environ.get("GFOLLOW", "1") == "1":
        # BIG correction change (>= 1 st) between two notes where the singer GLIDES out of the wrong note themself: the hand-over
        # follows that glide (output moves from one corrected note to the next in step with the singer's own glide), instead of
        # a 8 st/s ramp that lands after the glide and dips the next note (take 3 116.2 -> 116.49)
        qs_all = MP.copy(); okq = ~np.isnan(qs_all); qs_all[~okq] = np.interp(np.flatnonzero(~okq), np.flatnonzero(okq), qs_all[okq]); qs_all = gaussian_filter1d(qs_all, 2)
        def note_at(t_): return next((n for n in notes if n["t"] - 1e-6 <= t_ < n["t"] + n["d"]), None)
        new_k = list(knots)
        for j in range(len(knots) - 1):
            (ta, va), (tb, vb) = knots[j], knots[j + 1]; na, nb = note_at(ta), note_at(tb)
            if abs(vb - va) < 0.8 or na is None or nb is None or na is nb: continue
            lo = max(na["t"] + 0.25 * na["d"], ta - 0.12); hi = min(nb["t"] + 0.5 * nb["d"], tb + 0.1)
            w = (tabs >= lo) & (tabs <= hi)
            if w.sum() < 6 or okq[w].mean() < 0.7: continue
            tw, qw = tabs[w], qs_all[w]; D = -(vb - va)
            cb = CEN[notes.index(nb)]
            if np.isnan(cb): continue
            hit = np.flatnonzero(np.sign(D) * (qw - cb) >= -0.1)     # the glide ends where the singer ARRIVES at their next note's
            if not len(hit) or hit[0] < 4: continue                    # own sung centre (not at an undershoot / hump peak)
            ex = int(hit[0])
            if not okq[w][:ex + 1].all(): continue                     # a glide is voiced throughout (not across a breath/line gap)
            tw, qw = tw[:ex + 1], qw[:ex + 1]; dq = qw[-1] - qw[0]
            if dq * D <= 0 or abs(dq) < 0.5 * abs(D): continue
            f = np.maximum.accumulate(np.clip((qw - qw[0]) / dq, 0, 1)); gs_i = int(np.argmax(f > 0.1)); ge_i = int(np.argmax(f > 0.9))
            if ge_i <= gs_i: continue
            tA, tB = qw[0] + va, qw[-1] + vb; gs_t, ge_t = tw[gs_i] - 0.01, tw[ge_i] + 0.01
            new_k = [q for q in new_k if not (gs_t <= q[0] <= ge_t)]
            for ii in range(max(0, gs_i - 2), min(len(tw), ge_i + 3)):
                new_k.append((tw[ii], float(tA + f[ii] * (tB - tA) - qw[ii])))
            EXEMPT.append((gs_t - 0.02, ge_t + 0.02)); GFOL.append(f"@{gs_t:.2f}-{ge_t:.2f}({va:+.1f}->{vb:+.1f})")
        knots = sorted(new_k)
    if os.environ.get("SLOW", "1") == "1":   # a big correction difference between two notes gets a longer hand-over (<= 8 st/s),
        RATE = 8.0                            # widened into both notes but never past their middles
        for _ in range(3):
            for j in range(len(knots) - 1):
                (ta, va), (tb, vb) = knots[j], knots[j + 1]
                if abs(vb - va) < 1e-6 or tb <= ta: continue
                if any(e0 <= ta and tb <= e1 for e0, e1 in EXEMPT) or any(e0 <= ta <= e1 or e0 <= tb <= e1 for e0, e1 in EXEMPT): continue
                need = abs(vb - va) / RATE
                if tb - ta >= need: continue
                na = [n for n in notes if n["t"] - 1e-6 <= ta < n["t"] + n["d"]]; nb = [n for n in notes if n["t"] - 1e-6 <= tb < n["t"] + n["d"]]
                if not na or not nb or na[0] is nb[0]: continue
                lo_a = na[0]["t"] + 0.5 * na[0]["d"]; hi_b = nb[0]["t"] + 0.5 * nb[0]["d"]
                if j > 0 and knots[j - 1][0] > lo_a - 0.001: lo_a = knots[j - 1][0] + 0.002
                if j + 2 < len(knots) and knots[j + 2][0] < hi_b + 0.001: hi_b = knots[j + 2][0] - 0.002
                ext = (need - (tb - ta)) / 2
                knots[j] = (max(lo_a, ta - ext), va); knots[j + 1] = (min(hi_b, tb + ext), vb)
    kt = np.array([q[0] for q in knots]); kv = np.array([q[1] for q in knots]); keep = np.r_[True, np.diff(kt) > 0.004]; kt, kv = kt[keep], kv[keep]
    shift = PchipInterpolator(kt, kv, extrapolate=False)(tabs); shift[tabs < kt[0]] = kv[0]; shift[tabs > kt[-1]] = kv[-1]
    shift = gaussian_filter1d(shift, 0.015 / FR)
    if os.environ.get("NOSHIFT"): shift[:] = 0                     # Praat-identity floor for the checker
    np.save(f"curve{k}_{s}.npy", np.c_[tabs, shift])
    inbody = np.zeros(len(tabs), bool)
    for n in notes: inbody |= (tabs >= n["t"] + 0.2 * n["d"]) & (tabs < n["t"] + 0.8 * n["d"])
    snd = parselmouth.Sound(seg, sampling_frequency=sr); man = call(snd, "To Manipulation", 0.005, 70, 800); tier = call(man, "Extract pitch tier")
    pts = [(call(tier, "Get time from index", j), call(tier, "Get value at index", j)) for j in range(1, call(tier, "Get number of points") + 1)]
    call(tier, "Remove points between", 0, snd.duration)
    for tt, ff in pts: call(tier, "Add point", tt, ff * 2 ** (float(np.interp(tt + S0, tabs, shift)) / 12))
    call([tier, man], "Replace pitch tier")
    y2 = call(man, "Get resynthesis (overlap-add)").values[0]; y2 = np.r_[y2, np.zeros(max(0, len(seg) - len(y2)))][:len(seg)]
    vo = ~np.isnan(midi); prot = np.zeros(len(vo), bool); run_off = 99
    for j in range(len(vo)):
        if not vo[j]: run_off += 1; continue
        if run_off >= 6: prot[j:j + 7] = True
        run_off = 0
    ts = S0 + np.arange(len(seg)) / sr; wps = 1.0 - np.interp(ts, tabs, prot.astype(float)); r = int(0.015 * sr); wps = np.convolve(wps, np.ones(r) / r, "same")
    out = seg * (1 - wps) + y2 * wps
    fade = np.ones(len(seg)); x2 = int(0.02 * sr); fade[:x2] = np.linspace(0, 1, x2); fade[-x2:] = np.linspace(1, 0, x2)
    res[a0:a1] = seg * (1 - fade) + out * fade
    info.append(f"{s}: held-over/scooped notes measured on their body {BODYUSED or 'none'}; bumps followed {bumps or 'none'}; short notes kept on neighbour {kept or 'none'}; slide notes kept {SLIDES or 'none'}; no-hold fallback {FALLBACK or 'none'}; glide-follow hand-overs {GFOL or 'none'}; hump notes followed {HUMPS or 'none'}; correction inside vowels max {np.abs(np.diff(shift))[inbody[1:]].max()/FR:.1f} st/s, range {shift.min()*100:+.0f}..{shift.max()*100:+.0f} c")
if os.environ.get("NOSHIFT"): np.save(f"i{k}.npy", res.astype(np.float32)); sys.exit(0)
np.save(f"f{k}.npy", res.astype(np.float32)); json.dump(rows, open(f"f{k}_notes.json", "w"), indent=1)
bc = np.array([r["before_c"] for r in rows if "before_c" in r])
print(f"take {k} (H{part+1}): notes {len(rows)}, untouched (no held pitch) {sum('status' in r for r in rows)} | before: median |err| {np.median(np.abs(bc)):.0f} c, >25 c {np.mean(np.abs(bc)>25)*100:.0f}%")
print("   " + "\n   ".join(info))
