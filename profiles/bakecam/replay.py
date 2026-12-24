from matte import *
import os
from types import SimpleNamespace
path=Path(os.environ['R'])/'results/game6-20261212/path'
layout=read(path/'layout.json')
meta=read(path/'trace.json')
keys=('left','right','shoulder_down','wrist')
cfg=Config(engine='isaac',quality='rtx-speed',chess=True,cameras=keys)
specs=objects(cfg,dict(clock_pressed='right',pieces={sq:dict(x=0.,y=0.,symbol=meta['pieces'][sq])for sq in layout['order']}))
tracks={k:np.load(path/(k+'.npy'),mmap_mode='r')for k in keys}
def pose(i,k='shoulder_down'):
    row=tracks[k][i]
    l=dict(zip(layout['links'],row))
    o={t:{'pose':p}for t,p in zip(layout['objects'],row[len(l):])}
    return l,cameras(l),o
def save(p,a,q=95):
    assert cv.imwrite(str(p),cv.cvtColor(a,cv.COLOR_RGB2BGR),[cv.IMWRITE_JPEG_QUALITY,q])
def thumb(s,a):
    save(ROOT/'proof'/(s+'.jpg'),cv.resize(a,(624,round(a.shape[0]*624/a.shape[1])),interpolation=cv.INTER_AREA))

