from sorbonne import Config,Env,Q0
from sorbonne.model import *
import os,time
os.environ['SORBONNE_BG']='hybrid'
cfg=Config(engine='isaac',quality='rtx-speed',chess=True)
def action(i):
    q=Q0.copy();q[0]+=.15*np.sin(i*2*np.pi/45)
    return dict(q=q)
report={}
with Env(cfg) as e:
    ob,_=e.reset(seed=5)
    rr=e.renderer
    assert rr.background_active
    assert all(ob['rgb'][k].shape==tuple(RIG[k]['size'][::-1])+(3,) for k in cfg.cameras)
    print('Env.reset, poses, 4 images OK',flush=True)
    default=rr.stream.supported
    for rep in range(3):
        for m in (('live','hybrid') if rep!=1 else ('hybrid','live')):
            rr.stream.supported=default if m=='hybrid' else lambda cams:False
            samples=[]
            for j in range(-9,45):
                before=time.perf_counter()
                ob,*_=e.step(action(j))
                after=time.perf_counter()
                if j>=0:samples.append((after-before)*1000)
                assert bool(rr.background_active)==(m=='hybrid')
            report.setdefault(m,[]).extend(samples)
            print(rep,m,np.percentile(samples,[50,95]),flush=True)
    off=I.copy();off[0,3]=.03
    e.step(dict(cameras={'left':off}))
    assert not rr.background_active
    e.step(dict(cameras={'left':I.copy()}))
    assert rr.background_active
    e.reset(seed=6)
    assert e.renderer.background_active
    print('camera offsets and second reset OK')
write(ROOT/'reports/step.json',report)
