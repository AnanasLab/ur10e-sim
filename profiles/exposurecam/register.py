from search import *
from pathlib import Path
from functools import lru_cache
import json
from scipy.spatial.transform import Rotation
home=W/'runs/room1'
poses=[json.loads(line) for line in (home/'positions.jsonl').read_text().splitlines()]
qcam={}
for r in poses:
    if 'angle' in r:qcam.setdefault(r['angle'],r['q'])
qcam[0]=poses[0]['q']
extra=W/'runs/room2'
for x in (extra/'positions.jsonl').read_text().splitlines():
    d=json.loads(x)
    if 'angle' in d:qcam.setdefault(d['angle'],d['q'])
upper=json.loads((G.parent/'alignment/realsense_cameras.json').read_text())['cam_4_shoulder_up']
down=json.loads((W/'artifacts/rig.json').read_text())['cameras']['shoulder_down']
def yaw(a):
    t=np.eye(4);t[:3,:3]=Rotation.from_rotvec([0,0,a]).as_matrix()
    return t
def lens(angle,c):
    a=qcam[angle][0]
    if c==4:
        k=np.diag([1.5,1.5,1])@np.array(upper['K'])
        return k,np.array(upper['w2c'])@yaw(1.29984-a)
    from sorbonne.model import fk,cameras,last
    Tcam=cameras(last(fk(np.array(qcam[angle]),0)))['shoulder_down']
    return np.array(down['K']),np.linalg.inv(Tcam)
def warp(i,axis,coord,angle,cam):
    # Source pixels in an 800x600 thumbnail to a 960x540 D415 thumbnail.
    k,v=lens(angle,cam)
    d=np.linalg.inv(K[i-1])@np.array([[2.4,0,.7],[0,2.4,.7],[0,0,1.]])
    b=T[i-1,:3,:3]@d
    u=T[i-1,:3,3]
    scale=b[axis]/(coord-u[axis])
    w=np.vstack([b+np.outer(u,scale),scale])
    return np.diag([.5,.5,1.])@k@v[:3]@w
def project(M,points):
    return cv.perspectiveTransform(np.float64(points).reshape(-1,1,2),M).reshape(-1,2)
if __name__=='__main__':
    for i,axis,c,points in [
    (270,2,-.11,[411,380,533,454,725,355,700,342,797,292,690,265,580,314,620,382,540,322]),
    (270,0,-3.78,[460,68,416,88,681,87,683,240,425,191,704,135]),
    (269,0,-3.78,[531,90,729,82,719,209,538,204]),
    (268,1,-9.07,[464,78,632,73,630,197,473,203]),
    (269,2,-.10,[513,321,558,358,798,329,798,295])]:
        for aa,k in ([(30,3),(30,4),(25,4)] if axis==2 else [(0,4),(20,4),(25,4),(30,4)]):
            print(i,axis,aa,k,project(warp(i,axis,c,aa,k),points).round().astype(int).tolist())
    print('depth near', locate(270,[416,380,534,448,725,353,698,341,780,294,694,270]).round(3))
    print('clock',locate(271,[365,101]))
    for k in ['desk','wall','rear','screen']:
        pts=surface(*areas[k])
        print(k,np.percentile(pts[:,:3],[10,50,90],axis=0).round(3))
