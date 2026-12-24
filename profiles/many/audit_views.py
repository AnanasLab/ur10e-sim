"""Read archived pose estimates + raw camera snaps. No camera, controller or device access."""
import argparse,hashlib,json,sys,os,shutil
import statistics
from pathlib import Path
import cv2 as cv
import numpy as np
from sorbonne import Config,Env
from sorbonne.model import RIG
from sorbonne.paths import ROOT
from tools.scenarios import pose_for,fit
from tools.plate import project,img
from wide_profile import save,read

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def pose(plan,session,cache):
    directory=Path(plan['source'])/session
    f=sorted(directory.glob('[0-9]*.json'))[plan['snapshot']]
    a=read(f)
    assert len(a['pieces'])==32
    d=pose_for(dict(a,stock=[],pieces={k:{i:v[i] for i in ['x','y','yaw','symbol']} for k,v in a['pieces'].items()}))
    snap=lambda i:f.with_name(f.stem+'-'+str(i)+'.jpg')
    wr=snap(next(i for i,v in enumerate(a['cameras']) if v['camera']=='wrist'))
    record=Path(read(directory/'recording.json')['folder'])
    event=[line for line in (json.loads(l)for l in (record/'moves.jsonl').read_text().splitlines()) if line.get('event')=='snapshot'][plan['snapshot']]
    skew=event['time']-int(f.stem)/1e9
    assert abs(skew)<1.,skew
    opening,_=fit(img(wr))
    op=int(opening['pre'])
    d.update(q=np.asarray(a['view_q']),pre=0 if op<=6 else 227 if op>=220 else op)
    if a['pressed'] in ('left','right'):d['clock_pressed']=a['pressed']
    info=dict(session=session,path=str(f),pose_sha256=sha(f),wrist_sha256=sha(wr),pre=d['pre'],pressed=a['pressed'],pieces=len(d['pieces']),
              ignored_stock=len(a['stock']),q=d['q'].tolist(),board=d['board'].tolist(),clock=d['clock'].tolist(),
              record=record.name,video_s=event['video_s'],clock_difference_s=skew,views={})
    for i,c in enumerate(a['cameras']):
        k=c['camera']
        if k not in plan['expected_sides']:continue
        assert c['size']==RIG[k]['size']==plan['size'],(c['size'],RIG[k]['size'],ROOT)
        assert c['serial']=={'left':'333422301701','right':'341522301364'}[k]
        K=np.array(c['K'],float)
        K[:2,2]=[1279,799]-K[:2,2]
        kd=float(np.max(abs(K-RIG[k]['K'])))
        assert kd<.01,kd
        path=snap(i)
        src=img(path)
        oriented=np.ascontiguousarray(src[::-1,::-1])
        assert oriented.shape==(800,1280,3)
        cache[session,k]=oriented
        # The JPEG is the reference. Its rotation is checked against the recorder at the corresponding event.
        stream=record/(c['stream']+'.mp4')
        video=cv.VideoCapture(str(stream))
        try:
            assert video.isOpened(),stream
            rate=video.get(cv.CAP_PROP_FPS)
            index=int(round(rate*event['video_s']))
            assert 0<index<video.get(cv.CAP_PROP_FRAME_COUNT),(index,video.get(cv.CAP_PROP_FRAME_COUNT))
            assert video.set(cv.CAP_PROP_POS_FRAMES,index)
            ok,frame=video.read()
            assert ok and frame.shape==oriented.shape
            frame=cv.cvtColor(frame,cv.COLOR_BGR2RGB)
        finally:video.release()
        err=lambda b:float(np.mean(np.abs(frame.astype('i2')-b)))
        m0,m1=err(src),err(oriented)
        print('input',session,k,'K',round(kd,5),'video',index,round(m0,2),round(m1,2),flush=True)
        assert m1<m0,(m1,m0)
        info['views'][k]=dict(serial=c['serial'],filename=path.name,sha256=sha(path),stream=stream.name,
                     K_max_px=kd,frame=index,fps=rate,raw_jpeg_to_video=m0,rotated_jpeg_to_video=m1)
    assert set(info['views'])==set(plan['expected_sides'])
    return d,info

def metrics(k,board,real,sim,w):
    assert real.dtype==sim.dtype==np.uint8 and real.shape==sim.shape==(800,1280,3)
    err=np.abs(sim.astype(np.int16)-real)
    pts=np.array([[-.21625,-.21,0],[.21625,-.21,0],[.21625,.21,0],[-.21625,.21,0]])
    corners=np.rint(project(k,board,pts)).astype(np.int32)
    region=cv.fillConvexPoly(np.zeros(real.shape[:2],np.uint8),corners,1)!=0
    assert np.count_nonzero(region)>5000
    def edges(frame):
        return (cv.Canny(cv.cvtColor(frame,cv.COLOR_RGB2GRAY),40,120,L2gradient=True)>0)&region
    a,b=edges(real),edges(sim)
    def matched(x,y):
        return float(np.mean(cv.distanceTransform((~y).astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_PRECISE)[x]<=3.))
    recall=matched(a,b)
    precision=matched(b,a)
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return dict(full=float(err.mean()),centre=float(err[:,w:-w].mean()),wings=float((err[:,:w].mean()+err[:,-w:].mean())*.5),
                board=float(err[region].mean()),precision=precision,recall=recall,f1=f1,polygon=corners.tolist(),
                board_px=int(region.sum()),real_edges=int(a.sum()),sim_edges=int(b.sum()))

def audit(out,planfile,inputs,mode):
    quality=mode
    engine="isaac" if quality=="rtx-speed"else "mujoco"
    plan=read(planfile)
    assert sha(planfile)=='817dafe96ed6fcd2d583412212fa15cb528c9d9ee4d70e2dec17ec4d03cd69d0'
    assert (ROOT/'wide.json').is_file(),ROOT
    cv.setNumThreads(1)
    groups=('development','validation')
    cache={}
    states={}
    info={}
    for group in groups:
        for s in plan[group]:
            states[s],info[s]=pose(plan,s,cache)
    if inputs:return
    out.mkdir(exist_ok=True,parents=True)
    records=[];shots=[];means=[]
    for led in (plan['primary_led'],plan['also_test_led']):
        env=Env(Config(engine=engine,quality=quality,chess=True,led=led,seed=1209))
        try:
            for group in groups:
                part=[]
                for s in plan[group]:
                    obs,aux=env.reset(options=states[s])
                    assert obs['tick']==0
                    for k in plan['expected_sides']:
                        sim=obs['rgb'][k]
                        real=cache[s,k]
                        score=metrics(k,states[s]['board'],real,sim,plan['wing_px'])
                        part.append(dict(session=s,group=group,led=led,camera=k,**score))
                        print('COMPARE',s,k,led,*(round(score[i],3)for i in ('full','centre','wings','board','f1')),flush=True)
                        if group=='development':
                            src=Path(info[s]['path']).with_name(info[s]['views'][k]['filename'])
                            f=out/f'{k}-real.jpg'
                            if not f.exists():shutil.copyfile(src,f)
                            g=out/(f'{k}-sim.png' if led else f'{k}-sim-off.png')
                            assert cv.imwrite(str(g),cv.cvtColor(sim,cv.COLOR_RGB2BGR))
                            assert np.array_equal(img(g),sim)and np.array_equal(img(f)[::-1,::-1],real)
                            if led:
                                shots.append(dict(camera=k,session=s,real_sha256=sha(f),sim_sha256=sha(g)))
                            else:
                                pic=next(t for t in shots if t['camera']==k)
                                pic['sim_off_sha256']=sha(g)
                records.extend(part)
                means.append(dict(group=group,led=led,n=len(part),**{key:statistics.mean(r[key] for r in part) for key in ('full','centre','wings','board','precision','recall','f1')}))
        finally:
            env.close()
    assert len(records)==16 and len(shots)==2
    save(out/'record.json',dict(plan=plan,plan_sha256=sha(planfile),engine=engine,quality=quality,sessions=info,files=shots,rows=records,means=means))
    print('MEANS',means,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path(__file__).with_name('view_plan.json'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs-only',action='store_true')
    p.add_argument('--quality',choices=['studio','cycles','rtx-speed','mj'],default='studio')
    a=p.parse_args()
    import fcntl
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'audit.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        result=a.out/'record.json'
        if a.inputs_only or not result.exists():audit(a.out,a.plan,a.inputs_only,a.quality)
        else:
            assert read(result)['quality']==a.quality
            assert read(result)['plan_sha256']==sha(a.plan)
            for s in read(result)['files']:
                assert s['sim_off_sha256']==sha(a.out/(s['camera']+'-sim-off.png'))
            print('Existing comparison verified')
