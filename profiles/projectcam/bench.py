"""Paired timing for four native cameras, including simulation, after each warmup."""
from sorbonne import Config,Env,Q0
from sorbonne.model import *
import os,time,subprocess
os.environ['SORBONNE_BG']='project'
cfg=Config(engine='isaac',quality='rtx-speed',chess=True)
def action(i):
    q=Q0.copy();q[0]+=.15*np.sin(i*2*np.pi/45)
    return dict(q=q)
a={}
def gpu():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader']).decode().strip()
t=time.perf_counter
with Env(cfg) as e:
    ob,_=e.reset(seed=5)
    rr=e.renderer
    assert rr.background_active and all(ob['rgb'][k].shape==tuple(RIG[k]['size'][::-1])+(3,) for k in cfg.cameras)
    print('GPU',gpu(),'env ready',flush=True)
    stream=rr.stream
    rc=rr.capture
    spans=[]
    def capture(*args):
        start=t();r=rc(*args);spans.append(1000*(t()-start));return r
    rr.capture=capture
    try:
        for rep in range(3):
            for m in (('live','project') if rep!=1 else ('project','live')):
                rr.stream=stream if m=='project' else None
                rr.device.kit.call('gfx_bake_context','baked' if rr.stream else 'live')
                rr.background_active=bool(rr.stream)
                samples=[]
                for j in range(-10,45):
                    before=t()
                    ob,*_=e.step(action(j))
                    dt=(t()-before)*1000
                    if j>=0:samples.append([dt,spans[-1]])
                a.setdefault(m,[]).extend(samples)
                print(rep,m,'step,rgb',np.median(samples,axis=0),gpu(),flush=True)
    finally:
        rr.stream=stream;rr.capture=rc
    e.reset(seed=6)
    assert e.renderer.background_active
    print('second reset ok',flush=True)
for k,x in list(a.items()):
    a[k]=dict(n=len(x),median=np.median(x,0).tolist(),p95=np.percentile(x,95,axis=0).tolist(),in_time=sum(float(w[0])<1000/15 for w in x),mean=np.mean(x,0).tolist(),ms=x)
write(ROOT/'reports/speed.json',a)
