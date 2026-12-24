from pathlib import Path
import numpy as np, json, time, sys
Z=Path.home()/'chess-recordings'
S=Path.home()/'chess-play/runs'
F=Z/'game6-20261212-final'
load=lambda f:json.loads(f.read_bytes())
jl=lambda f:[json.loads(l)for l in f.read_text().splitlines() if l.strip()]
e=load(F/'edit.json')
src=[Z/x for x in e['sources']]
runs=[next(S.glob('real-20261212-'+t+'-*'))for t in ['212813','214717','220440']]
def domain(m):
    return float(np.median([s['time']-s['video_s'] for s in jl(m/'moves.jsonl') if s.get('video_s') is not None]))
def setup():
    import cv2 as cv
    from sorbonne.model import Config, RIG
    from sorbonne.render import Renderer
    from types import SimpleNamespace
    cv.setNumThreads(1)
    cfg=Config(chess=True,quality='studio',led=False)
    assert RIG['left']['size'][0]==1280
    return cfg,Renderer(SimpleNamespace(cfg=cfg,quality=cfg.quality,led=cfg.led))

cams=('wrist','shoulder_down','left','right')
names={k:{'left':'right','right':'left'}.get(k,k)for k in (*cams,'shoulder_other')}
sizes=dict(wrist=(1280,720),shoulder_down=(1920,1080),left=(1280,800),right=(1280,800),shoulder_other=(640,480))
serials=['218622271876','319522066131','333422301701','341522301364','323522061135']
N=e['frames']
assert N==sum(b-a for a,b in e['ranges'])==25870
FPS=e['fps']
assert FPS==15
def stamps(m):
    reads={k:np.loadtxt(m/(v+'.csv'),skiprows=1,delimiter=',')for k,v in names.items()}
    allr=np.vstack(list(reads.values()))
    rel=allr[:,0]-(allr[:,1]+allr[:,2]-1)/FPS
    lo=rel.max()-1/(2*FPS)-.00000051
    hi=min(rel.min()+1/(2*FPS)+.00000051,allr[:,0].min()+.00000051)
    assert lo<=hi, (hi,lo)
    t0=(lo+hi)/2
    times={}
    for k,x in reads.items():
        assert np.all(x[:-1,2]==np.diff(x[:,1])) and np.all(np.diff(x[:,0])>0)
        times[k]=np.repeat(x[:,0]-t0,x[:,2].astype(int))
    return times,(hi-lo)*1e3
def write(p,a):
    import os
    p=Path(p)
    tmp=p.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist()))
    tmp.replace(p)
def sha(f):
    import hashlib
    with f.open('rb')as r:return hashlib.file_digest(r,'sha256').hexdigest()

