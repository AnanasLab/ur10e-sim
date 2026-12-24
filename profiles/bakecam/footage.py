from scene6 import Reference
from sorbonne.model import *
from pathlib import Path
import cv2 as cv, os,numpy as np
cv.setNumThreads(2)
out=ROOT/'data'
path=Path(os.environ['R'])/'results/game6-20261212/path'
def get_poses(k):
    t=np.load(path/(k+'.npy'),mmap_mode='r')
    link=RIG[k].get('parent')
    T=np.array(RIG[k]['T_parent_optical'])
    return t[:,read(path/'layout.json')['links'].index(link)]@T if link else np.broadcast_to(T,(len(t),4,4))
def save(p,a):
    assert cv.imwrite(str(p),cv.cvtColor(a,cv.COLOR_RGB2BGR),[cv.IMWRITE_JPEG_QUALITY,94])
def sample():
    k='shoulder_down'
    T=get_poses(k)
    a=np.unwrap(np.arctan2(-T[:,0,2],-T[:,1,2]))
    np.save(out/'angles.npy',a)
    fit=np.arange(75,11500,163)
    test=np.arange(13500,len(a)-10)
    indices=fit[np.argmin(abs(a[fit,None]-np.linspace(a.min(),a.max(),7)[None,:]),axis=0)]
    print(np.rad2deg(a[fit]).min(),np.rad2deg(a[fit]).max(),np.rad2deg(a).min(),np.rad2deg(a).max(),indices,flush=True)
    for k in ('left','right','shoulder_down','wrist'):
        ref=Reference(k);T=get_poses(k)
        np.save(out/(k+'_T.npy'),T)
        for i in sorted(set([0,15100,25372]+(indices.tolist() if k=='shoulder_down' else []))):
            im=ref.read(i)
            save(ROOT/'proof'/f'{k}{i}.jpg',im)
            save(ROOT/'proof'/f'{k}{i}-t.jpg',cv.resize(im,(528,round(528*im.shape[0]/im.shape[1])),interpolation=cv.INTER_AREA))
        ref.close()
    print('sampled',flush=True)
    for k in ('left','right','shoulder_down'):
        ref=Reference(k)
        dest=out/k;dest.mkdir(exist_ok=True)
        for i in fit:save(dest/f'{i}.jpg',ref.read(i))
        ref.close()
        print(k,'learn',len(fit),flush=True)
if __name__=='__main__':sample()

