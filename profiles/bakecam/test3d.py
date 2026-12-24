from free import *
from sorbonne import Config, Env
import time,os
os.environ['SORBONNE_BG']='hybrid3d'
proof=ROOT/'runs/free'
with Env(Config(engine='isaac',quality='rtx-speed',chess=True)) as e:
    ob,_=e.reset(seed=5)
    stream=e.renderer.stream
    assert e.renderer.background_active and len(stream.h.xyz)==134509
    dt=[]
    for i in range(-10,90):
        q=Q0.copy();q[0]+=.15*np.sin(i*2*np.pi/45)
        before=time.perf_counter()
        ob,*_=e.step(dict(q=q))
        if i>=0:dt.append(1000*(time.perf_counter()-before))
        assert e.renderer.background_active
    print('hybrid3d steps',len(dt),np.median(dt),np.percentile(dt,95))
    stream.h.active=('wrist',)
    l,t,o=pose(15195)
    delta=[]
    for i in range(75):
        t['wrist']=camera(i/74)
        stream.begin(l,t,o)
        im=stream.finish({'wrist':np.load(proof/f'bare{i}.npy')})['wrist']
        delta.append(int(cv.absdiff(im,np.load(proof/f'full{i}.npy')).max()))
    print('max diff from reference',max(delta))
    assert max(delta)<=1
    write(ROOT/'reports/step3d.json',dict(dt=dt,delta=delta))
