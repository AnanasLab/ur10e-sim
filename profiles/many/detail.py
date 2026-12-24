"""Compare both D455 render sizes to precisely the same 1280x800 photos."""
from pathlib import Path
import tempfile, argparse, sys, os, subprocess, hashlib,statistics
import numpy as np
import cv2 as cv
from wide_profile import save,read
from sorbonne import Config, Env
from sorbonne.paths import ROOT
from sorbonne.model import RIG
from sorbonne.cycles import plain

def shots(folder,mode,engine,settings,wide):
    name='1280'if wide else '640'
    cfg=Config(engine=engine,quality=mode,seed=1209,led=False,chess=True)
    with Env(cfg)as env:
        for index,d in enumerate(settings):
            for key in ('q','board','clock'):d[key]=np.asarray(d[key])
            obs,_=env.reset(options=d)
            assert obs['tick']==0
            for k in ('left','right'):
                a=obs['rgb'][k]
                assert RIG[k]['size']==([1280,800]if wide else [640,480])
                assert a.shape==tuple(RIG[k]['size'][::-1]+[3]) and a.dtype==np.uint8
                np.save(folder/f'{index}-{k}-{name}.npy',a,allow_pickle=False)
            print('render',mode,index,name,flush=True)

def compare(mode,out):
    from audit_views import metrics, pose, sha
    planfile=Path(__file__).with_name('detail_plan.json')
    assert sha(planfile)=='e6c07507bb75297921eb8aeeb9efd92dbe31d29556086457a45f238e88f480fa'
    test=read(planfile)
    assert mode in test['qualities']
    case=planfile.with_name(test['source'])
    assert sha(case)=='817dafe96ed6fcd2d583412212fa15cb528c9d9ee4d70e2dec17ec4d03cd69d0'
    plan=read(case)
    assert (ROOT/'wide.json').is_file(),ROOT
    old=read(ROOT/'wide.json')
    source=Path(old['base'])
    assert (source/'sorbonne/env.py').is_file()and source!=ROOT
    engine='isaac'if mode=='rtx-speed'else 'mujoco'
    out.mkdir(exist_ok=True,parents=True)
    if (out/'record.json').is_file():
        assert read(out/'record.json')['mode']==mode
        return
    cache={};settings=[];files=[]
    which=plan['development']+plan['validation']
    for s in which:
        d,r=pose(plan,s,cache)
        settings.append(d)
        files.append(r['pose_sha256'])
    rows=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'cache',prefix='d455-check-')as h:
        tmp=Path(h)
        save(tmp/'state.json',plain(settings))
        env=dict(os.environ,PYTHONPATH=str(source))
        subprocess.run([sys.executable,'-u',__file__,'--small','--quality',mode,'--out',tmp],env=env,cwd=source,check=True)
        shots(tmp,mode,engine,read(tmp/'state.json'),True)
        y,x=np.indices((800,1280),dtype='f')
        xy=np.stack([319.5+.6*(x-639.5),239.5+.6*(y-399.5)],axis=2)
        for i,s in enumerate(which):
            for k in plan['expected_sides']:
                ref=cache[s,k]
                small=np.load(tmp/f'{i}-{k}-640.npy',allow_pickle=False)
                wide=np.load(tmp/f'{i}-{k}-1280.npy',allow_pickle=False)
                base=cv.remap(small,xy,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
                for tag,a,orig in [('small',base,small),('wide',wide,wide)]:
                    result=metrics(k,settings[i]['board'],ref,a,plan['wing_px'])
                    region=cv.fillConvexPoly(np.zeros(a.shape[:2],np.uint8),np.array(result['polygon'],np.int32),1)!=0
                    assert not region[:,:108].any()and not region[:,-108:].any()
                    def edge(frame):
                        return (cv.Canny(cv.cvtColor(frame,cv.COLOR_RGB2GRAY),40,120,L2gradient=True)!=0)&region
                    def distance(mask):
                        return cv.distanceTransform((~mask).astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_PRECISE)
                    target=edge(ref)
                    to_ref=distance(target)
                    def fscore(frame,tol):
                        b=edge(frame)
                        recall=float(np.mean(distance(b)[target]<=tol))
                        precision=float(np.mean(to_ref[b]<=tol))
                        return 2*recall*precision/(recall+precision) if recall+precision else 0.
                    tight=fscore(a,1.)
                    assert abs(fscore(a,3.)-result['f1'])<1.e-8
                    displaced=fscore(np.roll(a,test['control_shift_x'],axis=1),3.)
                    rows.append(dict(session=s,camera=k,profile=tag,split='validation'if i>0 else 'development',
                      sha256=hashlib.sha256(orig.tobytes()).hexdigest(),centre=result['centre'],board=result['board'],
                      f1_1=tight,f1_3=result['f1'],shifted=displaced,mask_pixels=result['board_px']))
    means={}
    for tag in ['small','wide']:
        sub=[x for x in rows if x['split']=='validation'and x['profile']==tag]
        assert len(sub)==6
        means[tag]={k:statistics.mean(r[k]for r in sub)for k in ['centre','board','f1_1','f1_3','shifted']}
    save(out/'record.json',dict(mode=mode,engine=engine,led=False,plan_sha256=sha(planfile),source_sha256=sha(case),inputs=files,
        rows=rows,means=means))
    print(mode,means,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--small',action='store_true')
    p.add_argument('--quality',choices=['studio','mj','rtx-speed','cycles'],required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    cv.setNumThreads(1)
    if a.small:shots(a.out,a.quality,'isaac'if a.quality=='rtx-speed'else 'mujoco',read(a.out/'state.json'),False)
    else:compare(a.quality,a.out.resolve())

