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

cfg=Config(engine='isaac' if mode.startswith('rtx')else 'mujoco',chess=True,quality=mode,cameras=('shoulder_down',),led=False,seed=1209)
L=last(fk(Q0,0))
def pt(k,p):return (L[k]@np.r_[np.array(p)/1000,1.])[:3] if k else np.array(p)/1000
s='shoulder_link';w='wrist_3_link'
views=[
 ('profile',s,[115,-272,464],[37,-121,464]),
 ('stand',s,[510,-706,360],[22,-80,309]),
 ('angle',s,[147,-289,466],[31,-117,460]),
 ('reverse',s,[0,0,0],[1,0,0]),
 ('horizontal',s,[0,0,0],[1,0,0]),
 ('table',s,[0,0,0],[1,0,0]),
 ('base',s,[165,-213,256],[0,-34,127]),
 ('top',s,[215,-183,400],[47,-116,470]),
 ('rear',s,[-102,-277,531],[20,-119,459]),
 ('wrist',w,[-80,325,190],[0,134,54]),
 ('flange',w,[144,266,163],[0,150,32]),
 ('gripper',w,[30,308,346],[0,185,36]),
 ('corner','',[889,-252,135],[677,-470,-42]),
 ('channel','',[601,-954,236],[684,-1078,28]),
 ('side','',[-535,-761,594],[-807,-931,726]),
 ('side2','',[935,-836,637],[755,-1005,728]),
 ('scene','',[770,-1490,790],[0,-330,440])]
with Env(cfg)as env:
 for key,k,o,t in views:
    if sys.argv[3:] and key not in sys.argv[3:]:continue
    transform=pose(pt(k,o),pt(k,t))
    F=json.loads((Path(os.environ['D'])/'proof/geometry.json').read_text())['fit']
    if key in ['profile','reverse']:
        direction=np.array(F['shoulder_up']['axes'])[:,0]
        aim=np.array([41,-121,469])
        transform=pose(pt(s,aim+(-220 if key=='profile' else 220)*direction),pt(s,aim))
    if key in ['horizontal','table']:
        f=F['shoulder_up' if key=='horizontal' else 'shoulder_down']
        local=np.eye(4);local[:3,:3]=np.array(f['axes'])@np.diag([-1.,-1.,1.])
        local[:3,3]=np.array(f['optical_mm'])/1000
        transform=L[s]@local
        if key=='table':assert np.max(abs(transform-cameras(L)['shoulder_down']))<1e-10
    offsets={'shoulder_down':np.linalg.inv(cameras(L)['shoulder_down'])@transform}
    obs,_=env.reset(options=dict(q=Q0.copy(),cameras=offsets))
    assert np.max(abs(env.cams['shoulder_down']-transform))<1e-6
    im=env.render(raw=True)['shoulder_down']
    print(key,im.shape,im.std(),flush=True)
    save(folder/(key+'.jpg'),im)
    Image.fromarray(im).resize((432,243),Image.Resampling.LANCZOS).save(folder/(key+'-t.jpg'),quality=92)
