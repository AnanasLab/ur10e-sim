"""Translation-only part of the one-panorama error along each frame's central ray."""
from sorbonne.model import *
import os
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
p=Path(os.environ['R'])/'results/game6-20261212/path'
out={}
layout=read(p/'layout.json')
for k in ('left','right','shoulder_down','wrist'):
    track=np.load(p/(k+'.npy'),mmap_mode='r')
    T=np.array(RIG[k]['T_parent_optical'])
    src=RIG[k].get('parent')
    poses=track[:,layout['links'].index(src)]@T if src else np.broadcast_to(T,(len(track),4,4))
    x=poses[:,:3,3]
    med=x[np.argmin(np.linalg.norm(x-np.median(x,axis=0),axis=1))]
    v=x-med
    K=np.array(RIG[k]['K'])
    body=np.einsum('tij,ti->tj',poses[:,:3,:3],v)
    def pcs(x):return np.percentile(x,[50,95,100]).round(4).tolist()
    def pixels(d):
        # Vector from the fixed panorama centre, expressed in the present camera frame.
        return pcs(np.linalg.norm(body[:,:2]*[K[0,0],K[1,1]],axis=1)/(d+body[:,2]))
    out[k]=dict(frames=len(x),median_viewpoint_mm=(med*1000).round(2).tolist(),delta_from_medoid_mm=pcs(np.linalg.norm(v,axis=1)*1000),span_xyz_mm=(np.ptp(x,axis=0)*1e3).round(2).tolist(),px1m=pixels(1),px2m=pixels(2))
    if k=='shoulder_down':
        q=np.unwrap(np.arctan2(x[:,1],x[:,0]))
        bins={}
        for angle in (.5,1,2,4,8):
            idx=np.floor((q-q.min())/np.deg2rad(angle)).astype(int)
            bins[angle]=len(set(idx))
        out[k].update(radius_mm=pcs(np.linalg.norm(x[:,:2],axis=1)*1000),angle_deg=float(np.rad2deg(np.ptp(q))),bins=bins)
print(json.dumps(out))
(ROOT/'proof/background.json').write_text(json.dumps(out,indent=2))

