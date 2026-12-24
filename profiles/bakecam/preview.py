from replay import *
from hybrid import Hybrid
from sorbonne.render import Renderer
from scene6 import Reference
cv.setNumThreads(2)
modes=('raw','difix','hybrid')
rr=Renderer(SimpleNamespace(cfg=cfg,quality=cfg.quality,led=False))
try:
    h=Hybrid(cfg,specs,rr.responses,modes)
    print('ready',len(h.xyz),flush=True)
    rr.reset(specs)
    for mode in ('live','baked'):
        print(mode,rr.device.kit.call('gfx_bake_context',mode),flush=True)
        for i in [24064,24082,24109,15100,15195]:
            l,t,o=pose(i)
            f=rr.capture(l,t,o)[1]
            if mode=='baked':
                r,ms=h.draw(l,t,o,f,modes,True)
                for k in keys:
                    print('leak',k,cv.countNonZero(np.uint8((ms[k]>0)&np.any(f[k]!=r['hybrid'][k],axis=2))),flush=True)
                print(i,[round(np.mean(ms[k]==0),3) for k in keys],flush=True)
            else:r={'live':f}
            for m,imgs in r.items():
                for k,a in imgs.items():
                    thumb(f'{m}{k}{i}',a)
                    if k=='shoulder_down':save(ROOT/'proof'/f'{m}{i}top.jpg',a[:420])
    h.close()
finally:rr.close()
