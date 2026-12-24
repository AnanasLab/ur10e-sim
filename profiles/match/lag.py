"""Arrival-to-state delays from motion signatures, with no colour fit or image shifts."""
from source6 import *
import cv2 as cv, multiprocessing as mp
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from scipy.optimize import minimize_scalar
srcroot=Path('survey')
# Fixed before replay. Test clocks on sessions II and III without re-tuning.
# Per 3 s window, compare blurred signed temporal differences in a small camera view.
# Repeated capture timestamps collapse. We keep their multiplicity for video metrics.
def solve(arg):
    i,k=arg
    a,b=e['ranges'][i];cv.setNumThreads(1)
    obs=np.load(srcroot/f'{i}-src-{k}.npy',mmap_mode='r')
    sim=np.load(srcroot/f'{i}-sim-{k}.npy',mmap_mode='r')
    tref=stamps(src[i])[0][k][a:b]*FPS-a
    r=[]
    for begin in range(12,len(tref)-37,45):
        end=min(len(tref)-11,begin+45)
        idx=np.arange(begin,end)
        step=2
        usable=(tref[idx+step]-tref[idx-step]>3.1)&(tref[idx+step]-tref[idx-step]<4.9)
        idx=idx[usable]
        if len(idx)<14:continue
        base=begin-11
        # Blur moves pixels into a common neighbourhood without warping.
        def blur(x):
            return np.stack([cv.GaussianBlur(u.astype('f'),(0,0),1.65)[2:-2:2,2:-2:2] for u in x[base:end+11]])
        x=blur(obs);y=blur(sim)
        ix=idx-base
        u=x[ix+step]-x[ix-step];v=y[4:]-y[:-4]
        baseenergy=float(np.sqrt((u*u).mean()))
        minenergy=3 if k=='wrist' else 1.35
        if baseenergy<minenergy:continue
        # suppress the brightest speculars. normalize temporal energy locally
        u=np.clip(u,-45,45);v=np.clip(v,-45,45)
        u=u.reshape(len(u),-1);v=v.reshape(len(v),-1)
        p=u@v.T;un=(u*u).sum();vf=(v*v).sum(1);cross=(v[1:]*v[:-1]).sum(1)
        pos=(tref[idx+step]+tref[idx-step])*.5-base-step
        rows=np.arange(len(idx))
        def corr(lag):
            t=pos-lag;j=np.floor(t).astype(int);w=t-j;z=1-w
            dot=np.sum(p[rows,j]*z+p[rows,j+1]*w)
            norm=np.sum(vf[j]*z*z+vf[j+1]*w*w+2*z*w*cross[j])
            return float(dot/np.sqrt(1+un*norm))
        offsets=np.arange(-2.,6.01,.25)
        c=np.array([corr(o)for o in offsets])
        n=int(np.argmax(c));center=offsets[n]
        if n==0 or n==len(c)-1:continue
        lag=float(minimize_scalar(lambda h:-corr(h),bounds=(center-.31,center+.31),method='bounded').x)
        score=corr(lag)
        if score<.33 or score-min(corr(lag-1.5),corr(lag+1.5))<.035:continue
        r.append([begin,lag*1000/15,score,corr(0),baseenergy])
    ar=np.array(r)
    print(i,k,len(r),np.round(np.percentile(ar[:,1],[10,25,50,75,90]),1),np.round(np.median(ar[:,2:4],axis=0),3),flush=True)
    return dict(session=i,camera=k,accepted=len(r),ms=np.percentile(ar[:,1],[10,25,50,75,90]),median_best_and_zero=np.median(ar[:,2:4],axis=0),points=ar)
if __name__=='__main__':
    assert (srcroot/'record.json').exists()
    with mp.get_context('spawn').Pool(9)as pool:
        out=pool.map(solve,[(i,k)for i in [0,1,2]for k in cams])
    write('lag.json',out)

