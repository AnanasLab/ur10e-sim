"""Render full D455 frames and check registration against the standard profile."""
import argparse, sys, os, hashlib, time
from pathlib import Path
import cv2 as cv
import numpy as np
from sorbonne import Config, Env
from sorbonne.model import RIG
from sorbonne.paths import ROOT, RESULT
from tests.benchmark import target, state
from wide_profile import save,read

def sequence(env,reference,start,actions):
    env.reset(options=start)
    for _ in range(4):env.step()
    samples=[]; stamps=[]
    begin=time.time()
    stamps.append(time.perf_counter_ns())
    for act in actions:
        samples.append(env.step(act))
        stamps.append(time.perf_counter_ns())
    end=time.time()
    assert len(samples)==15
    errs=[];distinct={k:set()for k in RIG};mins=10**9
    for j,(obs,rew,stop,trunc,info) in enumerate(samples,1):
        assert obs['tick']==(j+4)*16 and obs['frame_id']==j+4
        assert not(rew or stop or trunc) and info['contacts']
        mins=min(mins,len(info['contacts']))
        assert info.get('physics_events',obs['tick'])==obs['tick']
        errs.append(float(np.max(abs(state(info)-reference[j-1]))))
        for k,rgb in obs['rgb'].items():
            assert obs['frames'][k]['tick']==obs['tick']and not rgb.flags.writeable
            assert rgb.shape==(*RIG[k]['size'][::-1],3) and rgb.dtype==np.uint8 and rgb[6::13,6::13].std()>8
            distinct[k].add(hashlib.sha256(rgb[6::13,6::13].tobytes()).hexdigest())
    assert max(errs)<2e-5 and min(map(len,distinct.values()))>=12
    wall=(stamps[-1]-stamps[0])*1.e-9
    print('FULL MOTION 15 STEPS',wall,flush=True)
    return samples,dict(wall_s=wall,begin_unix=begin,end_unix=end,step_ns=np.diff(stamps).tolist(),
        error_max=max(errs),min_contacts=mins,distinct={k:len(v)for k,v in distinct.items()})
    
def check(engine,quality,out):
    base=Path(os.environ['SORBONNE_REFERENCE'])
    assert ROOT!=base.parent and read(ROOT/'wide.json')['base']==str(base.parent)
    for k in ('left','right'):assert RIG[k]['size']==[1280,800]
    directory=RESULT/'bench'/engine/quality/'motion'
    if (out/'record.json').is_file():return
    directory.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    cv.setNumThreads(1)
    reference=np.load(base/'bench'/engine/'off'/'trajectory.npy',allow_pickle=False)[3]
    start,actions=target()
    env=Env(Config(engine=engine,quality=quality,seed=1209,chess=True,led=True))
    results=[]
    signatures={k:set()for k in RIG}
    trials=[]
    try:
        samples,first=sequence(env,reference,start,actions)
        trials.append(first)
        for step,(obs,_,_,_,info)in enumerate(samples,1):
            assert obs['tick']==(step+4)*16
            assert np.max(abs(state(info)-reference[step-1]))<2e-5
            d=obs['rgb']
            assert set(d)==set(RIG)
            assert sum(a.nbytes for a in d.values())==15129600
            for k,img in d.items():
                assert img.shape==(*RIG[k]['size'][::-1],3) and img.dtype==np.uint8
                signatures[k].add(hashlib.sha256(img[6::13,6::13].tobytes()).hexdigest())
            if step not in (1,8,15):continue
            name=f'{step:02d}.npz'
            np.savez(directory/name,**d)
            with np.load(base/'bench'/engine/quality/'motion'/name,allow_pickle=False)as ref:
                for k,frame in d.items():
                    a=np.ascontiguousarray(frame)
                    b=np.ascontiguousarray(ref[k])
                    side=k in ('left','right')
                    if side:
                        # Area average and centre crop for this diagnostic only.
                        # Timed renders never rescale the sensor outputs.
                        low=cv.resize(a,(768,480),interpolation=cv.INTER_AREA)[:,64:704]
                    else:low=a
                    delta=np.abs(low.astype(np.int16)-b)
                    g1=cv.cvtColor(low,cv.COLOR_RGB2GRAY).astype(np.float32)
                    g2=cv.cvtColor(b,cv.COLOR_RGB2GRAY).astype(np.float32)
                    correlation=float(np.corrcoef(g1.ravel(),g2.ravel())[0,1])
                    shift,r=cv.phaseCorrelate(g2,g1)
                    row=dict(camera=k,step=step,shape=list(a.shape),mae=float(delta.mean()),p95=float(np.percentile(delta,95)),
                        correlation=correlation,shift_xy_px=shift,phase_response=float(r),
                        std=float(a.std()),wings_std=[float(a[:,:97].std()),float(a[:,-97:].std())] if side else [])
                    print('PROFILE',k,step,tuple(a.shape),round(row['mae'],3),round(correlation,5),[round(x,3)for x in shift],flush=True)
                    assert row['std']>8. and row['mae']<10 and correlation>.90,row
                    if side:
                        assert min(row['wings_std'])>5. and max(map(abs,shift))<3.,row
                        if step==8:
                            for tag,img in [('wide',a),('standard',b)]:
                                f=out/f'{k}-{tag}.png'
                                assert cv.imwrite(str(f),cv.cvtColor(img,cv.COLOR_RGB2BGR))
                                assert np.array_equal(img,cv.cvtColor(cv.imread(str(f)),cv.COLOR_BGR2RGB))
                                row[tag+'_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
                    results.append(row)
        if quality=='cycles':
            del samples
            for _ in range(2):
                block,row=sequence(env,reference,start,actions)
                trials.append(row)
                del block
    finally:
        env.close()
    distinct={k:len(v)for k,v in signatures.items()}
    assert min(distinct.values())>=12 and len(results)==12
    save(out/'record.json',dict(engine=engine,quality=quality,scene='003656',profile=read(ROOT/'wide.json'),distinct=distinct,checks=results,trials=trials))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('quality')
    parser.add_argument('--out',type=Path,required=True)
    o=parser.parse_args()
    check(o.engine,o.quality,o.out)

