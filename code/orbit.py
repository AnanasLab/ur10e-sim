"""Identify the new model from a fixed external inspection view and unmodified cameras."""
from sorbonne import Config,Env
from sorbonne.model import fk,last,cameras,Q0,ROOT
from pathlib import Path
import numpy as np,sys,json,os,time
from PIL import Image
mode=sys.argv[1]
folder=Path(sys.argv[2]).resolve()
folder.mkdir(exist_ok=True,parents=True)
def pose(origin,target):
    axis=np.subtract(target,origin)
    z=axis/np.linalg.norm(axis)
    x=np.cross(z,[0.,0.,1.])
    x/=np.linalg.norm(x)
    m=np.eye(4);m[:3,:3]=np.column_stack([x,np.cross(z,x),z]);m[:3,3]=origin
    return m
def save(p,img):
    assert img.dtype==np.uint8 and img.std()>10
    Image.fromarray(img).save(p,quality=95,subsampling=0)

# All motion is a pinhole inspection orbit around fixed link frames.
import subprocess
fps=24
s='shoulder_link';w='wrist_3_link'
shots=[
 ('stand',s,[600,-519,360],[406,-750,382],[15,-80,306],64),
 ('base',s,[176,-168,260],[110,-234,225],[0,-44,132],56),
 ('profile',s,[89,-339,472],[154,-289,458],[39,-115,465],60),
 ('top',s,[178,-236,421],[231,-81,392],[50,-117,470],72),
 ('grip',w,[-140,306,330],[122,293,310],[0,183,34],72),
 ('wrist',w,[109,302,141],[-86,339,164],[0,135,65],58),
 ('side2','',[943,-870,646],[864,-766,666],[752,-1004,726],64),
 ('side','',[-566,-746,589],[-520,-938,611],[-807,-931,726],66),
 ('corner','',[862,-223,125],[942,-335,76],[673,-470,-42],56),
 ('channel','',[564,-984,212],[652,-928,194],[682,-1077,26],46)]
cfg=Config(engine='isaac',chess=True,quality=mode,cameras=('shoulder_down',),led=True,seed=1209)
movie=folder/'Rig1290.mp4'
def pos(L,k,p):return (L[k]@np.r_[np.array(p)/1000,1.])[:3] if k else np.array(p)/1000
idx=0
with Env(cfg)as env:
    env.reset(options=dict(q=Q0.copy()))
    env.render(raw=True)
    t0=time.perf_counter()
    ff=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(fps),'-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-threads','6','-crf','18','-preset','fast','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE)
    timing={}
    try:
        for name,k,a,b,t,count in shots:
            timing[name]={'start':idx/fps,'frames':count}
            for i,u in enumerate(np.linspace(0,1,count)):
                f=u*.5+.5*(3*u*u-2*u**3)
                eye=np.array(a)*(1-f)+np.array(b)*f
                cams={'shoulder_down':pose(pos(env.links,k,eye),pos(env.links,k,t))}
                raw,_,stats=env.renderer.capture(env.links,cams,env.truth['objects'])
                if raw is None:raw=env.renderer.pinholes()
                im=raw['shoulder_down']
                assert im.shape==(1080,1920,3) and np.std(im[::16,::16])>10
                ff.stdin.write(im.tobytes());idx+=1
                if i in (0,count//2,count-1):
                    Image.fromarray(im).resize((320,180),Image.Resampling.LANCZOS).save(folder/(name+str(i)+'.jpg'),quality=92)
            print(name,idx,round(time.perf_counter()-t0,2),flush=True)
    finally:
        ff.stdin.close();assert ff.wait()==0
    elapsed=time.perf_counter()-t0
(folder/'shots.json').write_text(json.dumps(dict(quality=mode,fps=fps,frames=idx,render_encode_s=elapsed,shots=timing),indent=2))
