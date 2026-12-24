"""Paired held-out replay, all sensor outputs before video encoding."""
from replay import *
from hybrid import Hybrid
from sorbonne.render import Renderer
from scene6 import Reference
import time
start=24052
count=75
clip=list(range(start,start+count))
sample=sorted(set([15100]+np.linspace(13500,25860,24).round().astype(int).tolist()))
assert len(sample)==25 and not set(clip)&set(sample)
indices=clip+sample
dest=ROOT/'runs/check'
modes=('raw','difix','hybrid')
def record():
    cv.setNumThreads(2)
    dest.mkdir(exist_ok=True)
    rr=Renderer(SimpleNamespace(cfg=cfg,quality=cfg.quality,led=False))
    try:
        h=Hybrid(cfg,specs,rr.responses,modes)
        rr.reset(specs)
        for mode in ('live','baked'):
            rr.device.kit.call('gfx_bake_context',mode)
            for k in keys:
                t0=time.monotonic();h.active=(k,)
                ref=Reference(k)
                for j,i in enumerate(indices):
                    l,t,o=pose(i,k)
                    if j==0:
                        for _ in range(5):rr.capture(l,t,o)
                    f=rr.capture(l,t,o)[1]
                    p=dest/f'{k}-{i}-'
                    if mode=='live':
                        np.save(str(p)+'live.npy',f[k])
                        np.save(str(p)+'ref.npy',ref.read(i))
                    else:
                        r,m=h.draw(l,t,o,f,modes,True)
                        np.save(str(p)+'mask.npy',m[k])
                        np.save(str(p)+'bare.npy',f[k])
                        for name,a in r.items():
                            diff=cv.absdiff(a[k],f[k])
                            assert cv.norm(diff,cv.NORM_INF,mask=m[k])==0,(i,k,name)
                            np.save(str(p)+name+'.npy',a[k])
                ref.close()
                print(mode,k,len(indices),'t',round(time.monotonic()-t0,2),flush=True)
        h.close()
    finally:rr.close()
if __name__=='__main__':record()
