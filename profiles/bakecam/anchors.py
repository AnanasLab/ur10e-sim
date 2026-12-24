from sorbonne.model import *
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
out=ROOT/'data'
m=np.load(out/'shoulder_down_T.npy')
a=np.load(out/'angles.npy')
anchor=np.arange(np.floor(np.rad2deg(a.min())),np.ceil(np.rad2deg(a.max()))+1)
def pose(deg):
 t=I.copy();t[:3,:3]=R.from_rotvec([0,0,a[0]-np.deg2rad(deg)]).as_matrix()
 return t@m[0]
assert max(abs(pose(np.rad2deg(a[i]))-m[i]).max() for i in range(0,len(m),73))<1e-7
views={}
for k in ['left','right','shoulder_down']:
 for j,deg in enumerate(anchor if k=='shoulder_down' else [None]):
    T=pose(deg)if deg is not None else np.load(out/f'{k}_T.npy')[0]
    views[k if deg is None else f'a{j:02}']=dict(cam=k,T=T.tolist(),K=RIG[k]['K'],size=RIG[k]['size'],deg=deg)
# A cube of the far residual, viewed from the middle of the wrist workspace.
center=np.median(np.load(out/'wrist_T.npy')[:,:3,3],0)
for i,n in enumerate(np.r_[np.eye(3),-np.eye(3)]):
 up=[0,0,1] if i%3!=2 else [0,1,0];x=np.cross(n,up);y=np.cross(n,x)
 t=I.copy();t[:3,:3]=np.column_stack([x,y,n]);t[:3,3]=center
 views[f'cube{i}']=dict(cam='wrist',T=t.tolist(),K=[[504.,0,511.5],[0,504.,511.5],[0,0,1]],size=[1024,1024],deg=None)
write(out/'views.json',views)
g=np.load(ART/'surround/gaussian.npz')
np.save(out/'xyz.npy',g['xyz'])
print(len(views),len(g['xyz']),flush=True)

