import numpy as np, soundfile as sf, glob, sys
def f0(y, sr, hop=0.01, win=0.04):
    h=int(hop*sr); w=int(win*sr); out=[]
    e_all=np.sqrt(np.mean(y**2))
    for i in range(0,len(y)-w,h):
        x=y[i:i+w]; x=x-x.mean(); e=np.sqrt(np.mean(x**2))
        if e<0.15*e_all: out.append(np.nan); continue
        ac=np.correlate(x,x,'full')[w-1:]; ac/=ac[0]+1e-9
        lo,hi=int(sr/300),int(sr/70); k=lo+np.argmax(ac[lo:hi])
        out.append(sr/k if ac[k]>0.55 else np.nan)
    return np.array(out)
def runs(f):
    r=[];s=None
    for i,v in enumerate(f):
        if not np.isnan(v) and s is None: s=i
        if np.isnan(v) and s is not None:
            if i-s>=4: r.append((s,i))
            s=None
    if s is not None and len(f)-s>=4: r.append((s,len(f)))
    return r
st=lambda f:12*np.log2(f/100)
for p in sorted(glob.glob(sys.argv[1])):
    y,sr=sf.read(p); f=f0(y,sr); R=runs(f)
    if not R: print(p,'no voiced'); continue
    a,b=R[-1]; last=st(f[a:b]); allv=st(f[~np.isnan(f)])
    k=max(1,len(last)//3)
    prev=st(f[R[-2][0]:R[-2][1]]) if len(R)>1 else last
    print(f"{p:28s} last-run {b-a:2d}f rise {last[-k:].mean()-last[:k].mean():+5.1f}st  last-mean vs utt-median {last.mean()-np.median(allv):+5.1f}st  vs prev word {last.mean()-prev.mean():+5.1f}st  end {last[-k:].mean()-np.median(allv):+5.1f}")
