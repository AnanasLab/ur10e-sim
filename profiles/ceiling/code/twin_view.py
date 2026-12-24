"""Image-only interactive digital twin. Reads static poses and requests from a pipe."""
import os,sys,json,time,signal
wire=os.fdopen(os.dup(1),'wb',buffering=0)
os.dup2(2,1)
def send(meta,images=()):
    buf=json.dumps(dict(meta,sizes=[len(x) for x in images]),allow_nan=False,separators=(',',':')).encode()+b'\n'
    wire.write(buf+b''.join(images))

from pathlib import Path
import cv2 as cv,numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from types import SimpleNamespace
import replay as rp
from sorbonne.render import Renderer
from sorbonne.light import light
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
CAMS=list(rp.keys)
H=Path(os.environ['H'])
def pose(i):
    ls,_,_=rp.pose(i)
    q=rp.Q0.copy()
    for name,parent,frame,idx,ratio,axis in rp.LINKS:
        if idx is None:continue
        rel=np.linalg.inv(ls[parent]@frame)@ls[name]
        r=Rotation.from_matrix(rel[:3,:3]).as_rotvec()@axis
        q[idx]=r+np.pi*2*np.rint((q[idx]-r)/(np.pi*2))
    assert np.max(np.abs(rp.last(rp.fk(q,0))['tcp']-ls['tcp']))<1e-4
    return np.rad2deg(q).round(3).tolist()
def solve(q,pre,delta):
    # Relative xyz displacement in UR Base. Keep the tool orientation constant.
    A=rp.last(rp.fk(q,pre))['tcp']
    target=A[:3,3]+delta/1000
    def err(v):
        B=rp.last(rp.fk(v,pre))['tcp']
        return np.r_[B[:3,3]-target,Rotation.from_matrix(B[:3,:3]@A[:3,:3].T).as_rotvec()*.21]
    sol=least_squares(err,q,max_nfev=18,xtol=1e-7,bounds=(-np.pi*2,np.pi*2))
    if np.linalg.norm(sol.fun)>.0006 or np.abs(sol.x-q).max()>.42:
        return q,False
    return sol.x,True
def main():
    presets=[pose(i) for i in (0,24122,13500,17950)]
    presets.append(np.rad2deg(rp.Q0).round(3).tolist())
    _,_,objects=rp.pose(24122)
    env=SimpleNamespace(cfg=rp.cfg,quality=rp.cfg.quality,led=False)
    assert rp.ROOT==H/'twin' and (rp.ROOT/'data/direct.npz').is_file()
    review=json.loads((H/'room360/poses.json').read_text())
    engine=Renderer(env)
    def encode(im,live,single):
        h,w=im.shape[:2]
        limit=(704 if single else 416) if live else (1920 if single else 1152)
        if w>limit:im=cv.resize(im,(limit,round(h*limit/w)),interpolation=cv.INTER_AREA)
        return cv.imencode('.jpg',im[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,70 if live else 93])[1].tobytes()
    try:
        engine.reset(rp.specs)
        color=engine.color
        lamps=engine.device.kit.call('gfx_emitter_list')
        count=sum('Ceiling_fit_' in row[0] and row[4]>0 for row in lamps)
        assert count==9 and engine.bgmode=='hybrid'
        def draw(q,pre,steps):
            l=rp.last(rp.fk(q,pre)); cams=rp.cameras(l)
            start=time.perf_counter()
            for _ in range(steps):
                _,img,_=engine.capture(l,cams,objects)
            return l,img,round(1000*(time.perf_counter()-start),1)
        l,_,_=draw(np.deg2rad(presets[0]),58,9)
        send(dict(ready=True,cam=CAMS,presets=presets,review=review,background='twin',splat_count=engine.stream.h.splat_count,cameraColor=True,lights=count,quality=rp.cfg.quality))
        with ThreadPoolExecutor(4) as pool:
            for line in sys.stdin:
                req=json.loads(line)
                if req.get('quit'):return
                color.enabled=req.get('color',True)
                t=time.monotonic()
                q,pre=rp.check(np.deg2rad(req['q']),req['pre'])
                move=req.get('delta')
                ok=True
                if move is not None:q,ok=solve(q,pre,np.array(move))
                live=req.get('live',False); cam=req.get('cam','grid')
                subset=CAMS if cam=='grid' else [cam]
                ls,im,draw_ms=draw(q,pre,1 if live else 3)
                rendered=time.monotonic()
                images=list(pool.map(lambda k:encode(im[k],live,cam!='grid'),subset))
                send(dict(color=color.enabled,cam=subset,q=np.rad2deg(q).round(4).tolist(),pre=pre,moveOk=ok,
                          tcp=(ls['tcp'][:3,3]*1000).round(1).tolist(),gap=round(rp.gap(ls)*1e3,1),
                          draw_ms=draw_ms,passes=1 if live else 3,ms=round(1000*(rendered-t)),mode='preview' if live else 'full'),images)
    finally:
        engine.close()
if __name__=='__main__':
    try:main()
    except (EOFError,BrokenPipeError):pass






