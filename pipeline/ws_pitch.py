"""pYIN pitch of every take over both sections (cached), then match each take to H1-H4 by per-note held-frame centres."""
import json, os, numpy as np, soundfile as sf, librosa
from concurrent.futures import ProcessPoolExecutor
SR=48000; FR=0.005; SEC=[(104.4,132.6)]
H=json.load(open('harmony.json'))['voices']
def trk(k):
    out=f'p{k}.npz'
    if os.path.exists(out): return
    x,_=sf.read(f'audio/take_{k}.wav',always_2d=True); x=x.mean(1)
    T=[];M=[]
    for a,b in SEC:
        f0,vo,_=librosa.pyin(librosa.resample(x[int(a*SR):int(b*SR)],orig_sr=SR,target_sr=16000),fmin=80,fmax=700,sr=16000,hop_length=80,frame_length=1024)
        T.append(a+np.arange(len(f0))*FR); M.append(np.where(vo,librosa.hz_to_midi(np.where(np.isnan(f0),1,f0)),np.nan))
    np.savez(out,t=np.concatenate(T),m=np.concatenate(M))
if __name__=='__main__':
    with ProcessPoolExecutor(8) as ex: list(ex.map(trk,range(1,9)))
    for k in range(1,9):
        d=np.load(f'p{k}.npz'); t,m=d['t'],d['m']; row=[]
        for v in '0123':
            e=[]
            for q in H[v]:
                w=(t>=q['t']+0.3*q['d'])&(t<q['t']+0.8*q['d']); p=m[w]; p=p[~np.isnan(p)]
                if len(p)>3: e.append(np.median(p)-q['pitch'])
            e=np.array(e); row.append((round(float(np.median(np.abs(e)))*100), round(float(np.mean(np.abs(e)<0.5))*100)))
        print(f'take {k}: median |err| c / % within 50c  H1..H4:',row)
