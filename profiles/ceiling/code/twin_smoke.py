"""Both public solvers, replay, renderer separation, moving wrist timing and variation."""
from time import perf_counter as now
from dataclasses import replace
from pathlib import Path
import numpy as np
from sorbonne import Env,Config
from sorbonne.model import fk,last,cameras,ROOT,RIG,read,write
import cv2 as cv
cv.setNumThreads(1)
report={}
for engine in ['mujoco','isaac']:
    cfg=Config(engine=engine,chess=True)
    with Env(cfg) as env:
        a,_=env.reset(seed=41)
        assert not a['rgb']
        for _ in range(5):obs,*_=env.step()
        state=env.state()
        a=env.step()[0]
        b,_=env.restore(state)
        c=env.step()[0]
        assert np.allclose(a['q'],c['q']) and b['frame_id']==5 and c['frame_id']==6
        report[engine]={'restore':True,'time_s':env.time}
        print(engine,report[engine],flush=True)

cfg=Config(engine='mujoco',chess=True,quality='rtx-speed')
cfg.save(ROOT/'reports/profile.json')
assert Config.load(ROOT/'reports/profile.json')==cfg
with Env(cfg) as e:
    o,d=e.reset(seed=7)
    assert len(o['rgb'])==4 and d['visual_profile']['background']=='hybrid'
    assert all(v.shape==(RIG[k]['size'][1],RIG[k]['size'][0],3) and v.std()>4 and not v.flags.writeable for k,v in o['rgb'].items())
    fresh=e.render()
    assert all(fresh[k] is v for k,v in o['rgb'].items())
    r=e.renderer
    obs,_,_,_,d=e.step()
    assert obs['frame_id']==1
    report['mujoco']['visual']=d['visual_profile']
    report['room']={}
    row=read(ROOT.parent/'room360/poses.json')
    poses=[]
    for idx in [1,0,2,4,3]:
        for u in np.linspace(-1,1,12):
            l=last(fk(np.deg2rad(np.array(row[idx])+np.sin(u*np.pi/2)*np.array([12,0,0,4,6,0])),102))
            poses.append((l,cameras(l),e.truth['objects']))
    for mode in ('hybrid','mesh','mesh','hybrid'):
        r.cfg=replace(cfg,background=mode)
        r.bgmode=mode
        r.reset(e.specs)
        for i in range(10):r.capture(*poses[0])
        times=[]
        for pose in poses:
            t=now();_,rgb,_=r.capture(*pose);times.append((now()-t)*1000)
        report['room'].setdefault(mode,[]).extend(times)
        print(mode,np.percentile(times,[50,95]),flush=True)
    def sample(seed):
        r.cfg=replace(cfg,appearance_seed=seed)
        r.bgmode='hybrid'
        r.reset(e.specs)
        for _ in range(5):_,rgb,_=r.capture(*poses[0])
        lit=[z[4] for z in r.device.kit.call('gfx_emitter_list') if 'Ceiling_fit_' in z[0] and z[4]>0]
        assert len(lit)==9
        return rgb['left'],(r.sensor_gain.tolist(),r.stream.h.material_gains,lit)
    a,p=sample(341);b,q=sample(342);c,p2=sample(341)
    assert p==p2 and p!=q
    report['appearance']=dict(repeat_parameters=p==p2,repeat_mae=float(cv.absdiff(a,c).mean()),changed_mae=float(cv.absdiff(a,b).mean()))
    assert report['appearance']['repeat_mae'] < report['appearance']['changed_mae']
    print(report['appearance'],flush=True)
write(ROOT/'reports/smoke.json',report)
print('finished',flush=True)

