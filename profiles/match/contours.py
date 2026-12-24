"""Independent decode of the four delivered native MP4 files. No change in registration."""
from index6 import *
from scene6 import Reference
from pixels import rgb_hash,compare
from collections import Counter
import cv2 as cv
import multiprocessing as mp, argparse
def edges(img):
    g=cv.cvtColor(img,cv.COLOR_RGB2GRAY)
    return cv.Canny(cv.GaussianBlur(g,(5,5),1),40,90,apertureSize=3,L2gradient=True)
def dist(a,b,work):
    assert a.any() and b.any()
    m=cv.distanceTransform(255-b,cv.DIST_L2,5)
    take=a>0
    zone=work[take];d=m[take]
    # Index 0 background, 1 work cell. Weight by edge locations.
    return np.stack([np.bincount(zone,minlength=2),np.bincount(zone,weights=d,minlength=2),
                     np.bincount(zone,weights=np.float64(d<=2.),minlength=2)],axis=1)
def job(arg):
    root,out,k,start,end=arg
    cv.setNumThreads(1)
    b=Batch(root);ids=b.masks(k);c=Reference(k);table=b.read(k,'checks')
    native=b.read(k,'metrics')
    path=out/f'{k}_{start:06d}.npz'
    if path.exists():
        with np.load(path)as z:assert len(z['edges'])==end-start
        return k,start,path
    total=[];tally=[]
    hashes=[]
    seen={}
    try:
        for j,v in enumerate(read_images(b.movie(k),start,end),start):
            frame=v.to_ndarray(format='rgb24');ref=c.read(j+b.offset);mask=ids.read(j+b.offset)
            assert rgb_hash(ref)==table[j,1]
            assert np.array_equal(native[j,:,0],np.bincount(mask.ravel(),minlength=12))
            raw=compare(frame,ref,mask)
            if j==start or j%500==0:
                a=cv.absdiff(frame,ref)
                assert np.array_equal([a[mask==tag].sum()for tag in range(12)],raw[:,1])
                assert np.array_equal(((frame.astype('i2')-ref).astype('i4')**2).sum(),raw[:,2].sum())
            tally.append(raw)
            label=(mask>0).astype('u1')
            real=edges(ref);sim=edges(frame)
            total.append([dist(sim,real,label),dist(real,sim,label)])
            hashes.append(rgb_hash(frame))
        assert len(hashes)==end-start
        tmp=path.with_suffix('.partial')
        with tmp.open('wb')as stream:np.savez(stream,edges=np.array(total),rgb=np.array(tally),hashes=np.array(hashes,dtype='u8'))
        tmp.replace(path)
        return k,start,path
    finally:ids.close();c.close()
def summarize(x):
    # Reduce frames, cameras. Preserve direction and group inclusion.
    z=x.reshape(-1,2,2,3).sum(0)
    totals={}
    for k,a in zip(['all','work','background'],[z.sum(1),z[:,1],z[:,0]]):
        f,r=a;count,s,n=a.sum(0)
        p=f[2]/max(1,f[0]);rec=r[2]/max(1,r[0])
        totals[k]=dict(contour_pixels=int(count),mean_px=float(s/count) if count else None,matched2=int(n),
                       f1_2px=2.*p*rec/(p+rec) if p+rec else None,sim_to_real=f,real_to_sim=r)
    return totals
def run(root,out,poolsize):
    base=Batch(root)
    out.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    args=[]
    chunk=1080
    for start in range(0,base.n,chunk):
        for k in ('shoulder_down','wrist','left','right'):
            args.append((root,out,k,start,min(start+chunk,base.n)))
    results={k:[]for k in cams}
    with mp.get_context('spawn').Pool(poolsize)as pool:
        for j,(k,start,path) in enumerate(pool.imap_unordered(job,args)):
            results[k].append((start,path))
            if j%12==0:print(j+1,'of',len(args),'elapsed',round(time.monotonic()-t,3),flush=True)
    stats=[];rgb=[];video={}
    for k in cams:
        chunks=[];counts=[];hashes=[]
        for start,path in sorted(results[k]):
            with np.load(path)as x:
                chunks.append(x['edges']);counts.append(x['rgb']);hashes.extend(list(x['hashes']))
        assert len(hashes)==base.n
        longest=1;run=1
        for x,y in zip(hashes,hashes[1:]):
            run=run+1 if x==y else 1;longest=max(run,longest)
        video[k]=dict(sha256=sha(base.movie(k)),unique_decoded=len(set(hashes)),longest_exact_repeat=longest,decoded=base.n)
        stats.append(np.concatenate(chunks));rgb.append(np.concatenate(counts))
    x=np.stack(stats);v=np.stack(rgb)
    summary={'total':summarize(x),**{k:summarize(row)for k,row in zip(cams,x)}}
    after={'total':aggregate(v),**{k:aggregate(row)for k,row in zip(cams,v)}}
    assert np.all(v[:,:,:,0]==base.all('metrics')[:,:,:,0])
    z=dict(native=video,contours=summary,encoded=after,stage='decoded native h264',elapsed=time.monotonic()-t)
    write(out/'check.json',z)
    for k in summary:
        print(k,[round(summary[k][g]['mean_px'],3)for g in ['all','work','background']],[round(after[k][g]['mae'],3)for g in ['all','work','background']])
    print('VERIFIED',4*base.n,'frames',round(z['elapsed'],1),'s',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))

