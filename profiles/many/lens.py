"""Verify the native buffers and measure the profile's response on the same D455 shots."""
import argparse,hashlib,statistics
from pathlib import Path
import cv2 as cv
import numpy as np
from sorbonne import Config,Env
from sorbonne.optics import Response
from sorbonne.paths import ROOT
from audit_views import metrics, pose, sha
from wide_profile import save,read

def store(path,x):
    assert x.dtype==np.uint8 and x.shape==(800,1280,3)
    bgr=cv.cvtColor(x,cv.COLOR_RGB2BGR)
    assert cv.imwrite(str(path),bgr,[cv.IMWRITE_WEBP_QUALITY,101])
    decoded=cv.imread(str(path))
    assert np.array_equal(decoded,bgr)
    return dict(name=path.name,sha256=sha(path),rgb_sha256=hashlib.sha256(x.tobytes()).hexdigest())

def inspect(mode,out):
    base=Path(__file__).with_name('view_plan.json')
    assert sha(base)=='817dafe96ed6fcd2d583412212fa15cb528c9d9ee4d70e2dec17ec4d03cd69d0'
    assert (ROOT/'wide.json').is_file()
    plan=read(base)
    engine='isaac' if mode=='rtx-speed'else 'mujoco'
    out.mkdir(exist_ok=True,parents=True)
    if (out/'record.json').is_file():
        assert read(out/'record.json')['mode']==mode
        return
    cv.setNumThreads(1)
    cfg=Config(engine=engine,quality=mode,seed=1209,chess=True,led=False)
    images={};infos={};states={}
    for s in plan['development']+plan['validation']:
        states[s],infos[s]=pose(plan,s,images)
    images_saved={};rows=[]
    with Env(cfg)as env:
        for s,state in states.items():
            obs,_=env.reset(options=state)
            before=env.tick
            native=env.render(raw='native')
            pinhole=env.render(raw=True)
            after=env.render()
            assert before==env.tick==obs['tick']==0
            assert len(native)==len(pinhole)==len(after)==4
            for k in plan['expected_sides']:
                raw=native[k]
                fn=env.renderer.responses[k]
                ready=obs['rgb'][k]
                assert raw.shape==ready.shape==(800,1280,3)
                assert np.array_equal(raw,pinhole[k])and np.array_equal(ready,after[k])
                assert isinstance(fn,Response)
                assert obs['frames'][k]['tick']==before
                # Identity photometric response with the exact production lens map.
                identity=Response(fn,dict(shape=fn.shape,parameters=np.zeros(12),
                                      lut=np.repeat(np.arange(256)[:,None],3,1)))
                geometrical=identity(raw)
                check=np.abs(fn(raw).astype('i2')-ready)
                assert check.mean()<.03
                row=dict(session=s,camera=k,pose=infos[s]['pose_sha256'],real=infos[s]['views'][k]['sha256'],
                         group='development' if s in plan['development']else 'validation',tick=before,after_tick=env.tick,
                         shape=list(raw.shape),response_mae=float(check.mean()),max_delta=int(check.max()),
                         difference=float(np.abs(ready.astype('i2')-raw).mean()),scores={})
                for tag,a in [('native',raw),('distorted',geometrical),('sensor',ready)]:
                    result=metrics(k,state['board'],images[s,k],a,plan['wing_px'])
                    row['scores'][tag]={i:result[i]for i in ('full','centre','wings','board','precision','recall','f1')}
                    if s in plan['development']and tag!='distorted':
                        images_saved.setdefault(k,{})[tag]=store(out/f'{k}-{tag}.webp',a)
                rows.append(row)
                print(mode,s,k,'MAE on board',*[round(t['board'],3)for t in row['scores'].values()], 'CPU check',check.mean(),flush=True)
    use=[r for r in rows if r['group']=='validation']
    means={tag:{k:statistics.mean(r['scores'][tag][k]for r in use)for k in ('full','centre','wings','board','f1')}for tag in ('native','distorted','sensor')}
    assert len(rows)==8 and len(use)==6
    save(out/'record.json',dict(mode=mode,engine=engine,plan_sha256=sha(base),led=False,means=means,rows=rows,images=images_saved))
    print(mode,means,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quality',choices=['studio','mj','cycles','rtx-speed'],required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    inspect(a.quality,a.out.resolve())

