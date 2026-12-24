from sorbonne.model import *
from sorbonne.render import Renderer
from types import SimpleNamespace
import time,cv2 as cv
data=ROOT/'data'
views=read(data/'views.json')
cv.setNumThreads(2)
cfg=Config(engine='isaac',quality='rtx-still',robot=False,chess=False,cameras=('left','right','shoulder_down'))
rr=Renderer(SimpleNamespace(cfg=cfg,quality=cfg.quality,led=False))
rr.reset({})
try:
 for mode in ('raw','difix'):
    print(mode,rr.device.kit.call('gfx_bake_context',mode),flush=True)
    t0=time.monotonic()
    p=data/mode;p.mkdir(exist_ok=True)
    for j,key in enumerate([k for k in views if k.startswith('a')]):
        T={k:np.array(views[key if k=='shoulder_down' else k]['T'])for k in cfg.cameras}
        raw,_=rr.device.capture({},T,{})
        for k,r in raw.items():
            name=key if k=='shoulder_down' else k
            if k!='shoulder_down' and j:continue
            im=np.ascontiguousarray(r[:,:,:3])
            assert im.shape==(*RIG[k]['size'][::-1],3) and im.std()>5
            np.save(p/(name+'.npy'),im)
            if name in ('a00','a12','a21','a40','a52','left','right'):
                cv.imwrite(str(ROOT/'proof'/(mode+name+'.jpg')),cv.resize(im[:,:,::-1],(512,round(512*im.shape[0]/im.shape[1])),interpolation=cv.INTER_AREA))
        if j%20==0:print(mode,key,time.monotonic()-t0,flush=True)
finally:rr.close()

