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
cfg=Config(engine='isaac' if mode.startswith('rtx')or mode=='px' else 'mujoco',chess=True,quality=mode if mode!='px'else 'studio',led=False,seed=1209)
with Env(cfg)as env:
    obs,i=env.reset()
    for _ in range(2):obs,*_=env.step()
    for k,img in obs['rgb'].items():save(folder/(k+'.jpg'),img)
    print(ROOT,mode,'normal',flush=True)
    stats=[]
    if len(sys.argv)>3:
        for i in range(49):
            start=time.perf_counter()
            env.step()
            if i>=4:stats.append(1000*(time.perf_counter()-start))
        print(mode,np.round(np.percentile(stats,[50,95]),2),flush=True)
        (folder/'performance.json').write_text(json.dumps(stats))
    if mode=='px':sys.exit(0)
    env.configure_render(cameras=('shoulder_down',))
    q=Q0.copy()
    for j,(o,t)in enumerate([([.77,-1.49,.79],[0.,-.33,.44]),([-.82,-1.23,.7],[0.,-.31,.46]),([.65,-.95,1.08],[0.,-.49,.68]),([.08,-1.68,.74],[0.,-.32,.45]),([-.63,-.69,.55],[.03,-.33,.67])]):
        transform=pose(o,t)
        offsets={'shoulder_down':np.linalg.inv(cameras(last(fk(q,0)))['shoulder_down'])@transform}
        obs,_=env.reset(options=dict(q=q,cameras=offsets))
        assert np.max(abs(env.cams['shoulder_down']-transform))<1e-6
        im=env.render(raw=True)['shoulder_down']
        print(j,im.shape,im.std(),flush=True)
        if im.std()<10:continue
        save(folder/('arm%d.jpg'%j),im)
        print('arm',j,flush=True)


