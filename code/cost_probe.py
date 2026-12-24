"""RGB-only timing probe. Never modifies the deployed renderer or its data."""
import os,sys,shutil,time,json
from pathlib import Path
src=Path(os.environ['D']); root=Path(os.environ['R'])
tmp=src/'proof/background-probe'
tmp.mkdir(exist_ok=True)
for path in ('source','artifacts','configs','cache','results','wide.json'):
    if not (tmp/path).exists():(tmp/path).symlink_to(src/path)
shutil.copytree(src/'sorbonne',tmp/'sorbonne',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
f=tmp/'sorbonne/rtx.py'
s=f.read_text()
assert '    def room_test(' in s
f.write_text(s.replace('    def room_test(','''    def bg_active(self, state):
        self.splats.SetActive(state)
        return bool(self.splats.IsActive())
    def room_test('''))
sys.path.insert(0,str(tmp))
from sorbonne.model import *
from sorbonne.render import Renderer
from types import SimpleNamespace
import cv2 as cv
cv.setNumThreads(1)
assert ROOT==tmp
p=root/'results/game6-20261212/path'
layout=read(p/'layout.json')
track=np.load(p/'wrist.npy',mmap_mode='r')
ix=np.array([layout['links'].index(k) for k in last(fk(Q0,0))])
# Sample identical consecutive moving frames from the recorded trajectory in every pass.
movement=np.linalg.norm(np.diff(track[:,layout['links'].index('wrist_3_link'),:3,3],axis=0),axis=-1)
n=40;warm=12
start=int(np.argmax(np.convolve(movement,np.ones(n+warm),'valid')))
poses=[]
for row in track[start:start+n+warm]:
    link=dict(zip(layout['links'],row))
    poses.append((link,cameras(link)))
results={}
def run(mode,active):
    cfg=Config(engine='isaac' if mode.startswith('rtx')else 'mujoco',chess=True,quality=mode,cameras=active)
    specs=objects(cfg,{})
    rr=Renderer(SimpleNamespace(cfg=cfg,quality=mode,led=False))
    try:
        rr.reset(specs)
        raster=mode=='studio'
        if raster:draw=rr.device.splat
        arms=('on','off') if not raster or len(active)==2 else ('on','sides_off','shoulder_off','wrist_off','off')
        raw={k:[] for k in arms}
        signature={}
        for rep in range(3):
            for variant in (arms if rep!=1 else arms[::-1]):
                if raster:
                    def hook(k,*args):
                        if variant=='off' or (variant=='sides_off'and k in ('left','right')) or (variant=='shoulder_off'and k=='shoulder_down') or (variant=='wrist_off'and k=='wrist'):return
                        return draw(k,*args)
                    rr.device.splat=hook
                else:
                    on=variant=='on'
                    assert rr.device.kit.call('gfx_bg_active',on)==on
                times=[]
                for l,c in poses:
                    t=time.perf_counter()
                    _,imgs,_=rr.capture(l,c,specs)
                    times.append((time.perf_counter()-t)*1e3)
                assert all(x.std()>7 for x in imgs.values())
                signature[variant]=[round(float(imgs[k].mean()),2) for k in active]
                raw[variant].append(times[warm:])
        print(mode,len(active),{k:np.median(x,axis=1).round(2).tolist() for k,x in raw.items()},signature,flush=True)
        assert signature['on']!=signature['off']
        results[mode+'_'+str(len(active))]=dict(start=start,signatures=signature,ms=raw)
        (src/'proof/bg-cost.json').write_text(json.dumps(results))
    finally:rr.close()
for mode in ['studio','rtx-speed']:
    run(mode,CAMERAS)
    run(mode,('left','right'))

