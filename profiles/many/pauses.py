"""Locate persistent long steps. Observe Python GC in the physics worker only."""
import argparse, gc, json, os, time, tempfile
from pathlib import Path
import cv2 as cv
import numpy as np
from sorbonne import Config,Env
from sorbonne.paths import ROOT
from tests.benchmark import target,state
from wide_profile import save

def trial(quality,gpu):
    start,actions=target()
    ref=Path(os.environ['SORBONNE_REFERENCE'])
    source=ref/('devices/freshgpu/off'if gpu else 'bench/isaac/off')
    expected=np.load(source/'trajectory.npy',allow_pickle=False)[3]
    assert ('CreateEnableGPUDynamicsAttr(True)'in (ROOT/'sorbonne/physx.py').read_text())==gpu
    cv.setNumThreads(1)
    cfg=Config(engine='isaac',quality=quality,seed=1209,chess=True,led=True)
    records=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'cache')as d:
        os.environ['SORBONNE_PROFILE_STEPS']=d
        with Env(cfg)as env:
            env.reset(options=start)
            offset=np.eye(4);offset[0,3]=.0044
            env.step(dict(cameras={k:offset for k in cfg.cameras}))
            for j in range(-1,5):
                env.reset(options=start)
                for _ in range(4):env.step()
                gc.collect()
                outputs=[]
                for action in actions:
                    t0=time.perf_counter()
                    z=env.step(action)
                    end=time.perf_counter()
                    outputs.append((t0,end,z))
                for i,(t0,t1,(obs,_,_,_,info))in enumerate(outputs,1):
                    assert obs['tick']==(i+4)*16
                    assert len(obs['rgb'])==(0 if quality=='off'else 4)
                    assert all(obs['frames'][k]['tick']==obs['tick']for k in obs['rgb'])
                    diff=abs(state(info)-expected[i-1])
                    assert diff[:,:16].max()<2e-6 and diff[:,16:].max()<2e-5
                    records.append(dict(trial=j,step=i,t0=t0,t1=t1,physics_s=info['timings_s']['physics']))
        file,=Path(d).glob('physx-*.jsonl')
        events=[json.loads(line)for line in file.read_text().splitlines()]
    stats=[]
    for r in records:
        overlaps=[(max(0.,min(e['t1'],r['t1'])-max(e['t0'],r['t0'])),e['gc'])for e in events]
        r['overlap_s']=sum(ms for ms,g in overlaps)
        r['generation']=[g for ms,g in overlaps if ms>0]
        if r['t1']-r['t0']>.10:stats.append(r)
    print(quality,gpu,'long steps',[(x['trial'],x['step'],round((x['t1']-x['t0'])*1000,1),
          round(x['physics_s']*1000,1),round(x['overlap_s']*1000,1),x['generation'])for x in stats][:8],flush=True)
    return dict(records=records,events=events)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--quality',choices=['studio','off'],default='studio')
    a=p.parse_args()
    early=(ROOT/'initial-collection.json').is_file()
    o=a.out/(('primed-'if early else 'pause-')+a.quality+'-'+('gpu'if a.gpu else 'cpu'))
    o.mkdir(parents=True,exist_ok=True)
    if not(o/'record.json').is_file():
        os.environ.update(SORBONNE_KIT_PHYSICS_THREADS='16',OMP_THREAD_LIMIT='6',OMP_NUM_THREADS='6',OMP_WAIT_POLICY='PASSIVE')
        save(o/'record.json',dict(quality=a.quality,gpu=a.gpu,launches=[trial(a.quality,a.gpu)for _ in range(3)]))

