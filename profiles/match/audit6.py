"""Validate the complete 15 Hz timeline and independent render passes before delivery."""
import argparse, csv, gzip, os
from fractions import Fraction
import av
import cv2 as cv
from index6 import *

cv.setNumThreads(1)
checks=(0,259,4226,4227,9530,18582,19091,19092,25780,25869)

def timeline(path,w,h,total):
    with av.open(str(path))as c:
        assert len(c.streams)==1,path
        v=c.streams.video[0]
        assert (v.width,v.height,v.frames,v.start_time)==(w,h,total,0),(path,v.width,v.height,v.frames)
        assert v.average_rate==15 and v.duration*v.time_base==Fraction(total,15)
        factor=int(1/v.time_base/15)
        pts=[];prev=None;keys=[]
        for x in c.demux(v):
            if not x.size:continue
            assert x.duration==factor and x.pts%factor==0
            if prev is not None:assert x.dts>prev
            prev=x.dts;pts.append(x.pts//factor)
            if x.is_keyframe:keys.append(x.pts//factor)
        assert sorted(pts)==list(range(total)),path
        assert keys[0]==0 and max(np.diff(keys+[total]))<=60,(path,keys[:6])
    return dict(width=w,height=h,frames=total,pts_step='1/15',keyframes=len(keys),
                max_gop=int(max(np.diff(keys+[total]))),bytes=path.stat().st_size,sha256=sha(path))

def get_frame(p,f):
    result=list(read_images(p,f,f+1))
    assert len(result)==1
    return result[0].to_ndarray(format='rgb24')

def check_plane(frame,x,y,w,h,height,truth,ref):
    # Compare the mask stored at half resolution to a rasterization at full resolution.
    area=frame[height+y//2:height+(y+h)//2,x//2:(x+w)//2,1]
    matte=cv.resize((truth>0).astype('f'),(w//2,h//2),interpolation=cv.INTER_AREA)
    a=area>=128;b=matte>=.5
    iou=np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))
    sim=frame[y:y+h,x+frame.shape[1]//2:x+w+frame.shape[1]//2]
    real=frame[y:y+h,x:x+w]
    target=cv.resize(ref,(w,h),interpolation=cv.INTER_AREA)
    delta=float(cv.absdiff(sim,target).mean())
    assert iou>.93 and delta<18 and real.std()>8,(iou,delta)
    return dict(iou=iou,sim_colour_mae=delta)

def verify(base,proxy):
    os.chdir(base)
    a=load(Path('stats/data.json'))
    b=Batch('render-1')
    assert a['n']==b.n==N and a['hz']==FPS and a['title']=='Game 6'
    assert len(a['steps'])==50 and a['steps'][-1]['end']==N-90
    score=load(Path('quality/check.json'))
    assert all(score['native'][k]['decoded']==N for k in cams)
    ref_hash=b.all('checks')[:,:,0]
    values=b.all('metrics')
    errors=aggregate(values)
    assert errors==a['overall']['total']
    diffs={}
    for i in (1,2,3):
        source=Batch(f'pure-{i}')
        h=source.all('checks')[:,:,0]
        assert h.shape==(4,N) and np.all(h)
        diffs[f'pure-{i}']={k:int(np.count_nonzero(u!=v)) for k,u,v in zip(cams,ref_hash,h)}
    print('Native RGB hash differences vs production',diffs,flush=True)
    counts={k:0 for k in cams}
    with gzip.open('stats/frames.csv.gz','rt')as f:
        for row in csv.DictReader(f):
            k=row['camera'];n=counts[k];j=cams.index(k)
            assert int(row['frame'])==n
            r=values[j,n,:,0:2]
            for label,idx in [('all',slice(None)),('work',slice(1,None)),('background',slice(0,1))]:
                assert (int(row[label+'_pixels']),int(row[label+'_sum_abs']))==tuple(r[idx].sum(0))
            counts[k]+=1
    assert set(counts.values())=={N}
    print('Verified frame sums',counts,flush=True)
    files={};pp=Path('twins')/(proxy+'.mp4')
    settings=load(pp.with_suffix('.json'))
    t=settings['tile_width'];h=t*19//16
    assert t%32==0 and settings['limit']==N and settings['first']==0
    files['all']=timeline(pp,4*t,3*h//2,N)
    compact={f:get_frame(pp,f)for f in checks}
    compare={}
    for i,k in enumerate(cams):
        w,v=sizes[k];movie=b.movie(k)
        hd=Path('twins')/(k+'.mp4')
        bit=load(hd.with_suffix('.json'))
        assert bit['source_hashes_checked']==bit['mask_area_checked']==N
        files['render-'+k]=timeline(movie,w,v,N)
        assert files['render-'+k]['sha256']==score['native'][k]['sha256']
        files[k]=timeline(hd,2*w,3*v//2,N)
        m=b.masks(k);samples={}
        for f in checks:
            ref=get_frame(movie,f);truth=m.read(f)
            assert np.bincount(truth.ravel(),minlength=12).tolist()==values[i,f,:,0].tolist()
            d=check_plane(get_frame(hd,f),0,0,w,v,v,truth,ref)
            z=check_plane(compact[f],(i%2)*t,0 if i<2 else t*9//16,t,t*v//w,h,truth,ref)
            samples[str(f)]=dict(hd=d,overview=z)
        m.close();compare[k]=samples
        print(k,'validated',N,'PTS, min mask IoU',min(j[l]['iou']for j in samples.values()for l in j),flush=True)
    return dict(frames=N,raw=errors,decoded=score['encoded']['total'],proxy=proxy,files=files,
                csv_rows=counts,spots=compare,changes_in_rgb_hash=diffs)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--proxy',default='all')
    p.add_argument('--out',default='audit.json')
    args=p.parse_args()
    write(args.out,verify(Path.cwd(),args.proxy))
    print('PASS')
