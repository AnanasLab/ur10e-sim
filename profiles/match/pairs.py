"""Deliver reference/render/mask in a single seekable video, preserving the camera frame index."""
from index6 import *
from scene6 import Reference
from pixels import rgb_hash
import cv2 as cv
import subprocess as sp, multiprocessing as mp, time, argparse
def ff(path,w,h,quality='native'):
    if quality=='native':
        codec='-c:v h264_nvenc -preset p5 -rc vbr -b:v 0 -cq 20 -spatial-aq 1 -aq-strength 7 -bf 3 -rc-lookahead 22 -g 45'
    else:
        codec=f'-c:v libx264 -threads 10 -preset medium -crf {quality} -g 45 -bf 3 -sc_threshold 0'
    return sp.Popen((f'ffmpeg -v error -nostdin -y -f rawvideo -pix_fmt rgb24 -s {w}x{h} -r 15 -i - -an -filter_threads 2 {codec} -pix_fmt yuv420p -movflags +faststart').split()+[str(path)],stdin=sp.PIPE)
def check(path,total,w,h):
    info=json.loads(sp.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,avg_frame_rate,nb_frames,width,height,duration,start_time','-of','json',str(path)]))['streams'][0]
    assert (info['width'],info['height'])==(w,h) and info['avg_frame_rate']=='15/1'
    assert int(info['nb_frames'])==total and float(info['start_time'])==0 and abs(float(info['duration'])-total/15)<.00001
    return dict(**info,bytes=path.stat().st_size,path=str(path))
def frame_source(base,k,a,b):
    raw=Batch(base)
    src=Reference(k)
    masks=raw.masks(k)
    track=raw.read(k,'checks')
    counts=raw.read(k,'metrics')
    expected=counts[:,:,0].sum(1)-counts[:,0,0]
    offset=raw.offset
    generator=read_images(raw.movie(k),a-offset,b-offset)
    try:
        for n,r in enumerate(generator,a):
            mask=masks.read(n)
            assert cv.countNonZero(mask)==expected[n-offset]
            real=src.read(n)
            assert rgb_hash(real)==track[n-offset,1],(k,n)
            sim=r.to_ndarray(format='rgb24')
            assert sim.shape==real.shape
            yield n,real,sim,mask
    finally:
        masks.close();src.close()
def dual(job):
    base,folder,k,lo,hi,width,codec=job
    p=Path(folder)
    cv.setNumThreads(1);t0=time.perf_counter()
    w,h=sizes[k]
    W,H=width,round(h*width/w)
    assert W%4==H%4==w%4==h%4==0
    # Only used for mastering the offline mosaic. Native mask stays lossless in the raw directory.
    small=p/(k+'.tiles')
    width2=2*w;height2=h+h//2
    target=p/(k+'.mp4')
    count=0
    video=ff(target,width2,height2,codec)
    pic=np.zeros((height2,width2,3),'u1')
    sub=np.empty((H,2*W,3),'u1')
    try:
        with small.open('wb',buffering=4<<20)as buf:
            for n,real,sim,mask in frame_source(base,k,lo,hi):
                pic[:h,:w]=real;pic[:h,w:]=sim
                matte=cv.resize(cv.threshold(mask,0,255,cv.THRESH_BINARY)[1],(w//2,h//2),interpolation=cv.INTER_AREA)
                pic[h:,:w//2]=matte[:,:,None]
                video.stdin.write(pic)
                cv.resize(pic[:h],(2*W,H),dst=sub,interpolation=cv.INTER_AREA)
                buf.write(sub)
                buf.write(cv.resize(matte,(W//2,H//2),interpolation=cv.INTER_AREA))
                if count==0 or (n in [0,259,2508,9530,18582,25579,25869]):
                    cv.imwrite(str(p/f'{k}-{n}-native.jpg'),pic[:h,:,::-1],[cv.IMWRITE_JPEG_QUALITY,93])
                count+=1
                if count%6000==0:print('Pairing',k,count,round(time.perf_counter()-t0,1),'s',flush=True)
    finally:
        video.stdin.close()
        assert video.wait()==0
    assert count==hi-lo
    info=check(target,count,width2,height2)
    info.update(tile_width=W,tile_height=H,first=lo,limit=hi,elapsed=time.perf_counter()-t0,source_hashes_checked=count,mask_area_checked=count)
    assert small.stat().st_size==count*(6*W*H+W*H//4)
    write(p/(k+'.json'),info)
    print('native',k,count,round(info['elapsed'],2),info['bytes'],flush=True)
    return info
def mosaic(p,output_name,width,quality,limit=None,start=0):
    cv.setNumThreads(1)
    start_time=time.perf_counter()
    inf=[load(p/(k+'.json'))for k in cams]
    assert all(m['limit']==inf[0]['limit']and m['first']==inf[0]['first'] and m['tile_width']==inf[0]['tile_width']for m in inf)
    total=inf[0]['limit']-inf[0]['first']
    till=total if not limit else min(start+limit,total)
    w=inf[0]['tile_width'];h0=inf[0]['tile_height'];h1=inf[-1]['tile_height'];h=h0+h1
    assert width%32==0 and width<=w
    sources=[]
    for k,info in zip(cams,inf):
        fh=(p/(k+'.tiles')).open('rb',buffering=1<<20)
        step=(w*info['tile_height']*25)//4
        fh.seek(step*start)
        sources.append((fh,step,info['tile_height']))
    pic=np.zeros((h+h//2,4*w,3),'u1')
    tw=4*width;th=width*19//16;H=th+th//2
    target=p/output_name
    video=ff(target,tw,H,quality)
    try:
        for fr in range(start,till):
            for i,(fh,step,ch)in enumerate(sources):
                y=0 if i<2 else h0;x=w*(i%2)
                a=fh.read(step)
                assert len(a)==step
                buf=np.frombuffer(a,'u1')
                tile=buf[:6*w*ch].reshape(ch,2*w,3)
                mask=buf[6*w*ch:].reshape(ch//2,w//2)
                pic[y:y+ch,x:x+w]=tile[:,:w];pic[y:y+ch,x+2*w:x+3*w]=tile[:,w:]
                pic[h+y//2:h+(y+ch)//2,x//2:(x+w)//2]=mask[:,:,None]
            v=pic if tw==4*w else cv.resize(pic,(tw,H),interpolation=cv.INTER_AREA)
            video.stdin.write(v)
            if fr==start or fr==259:
                assert cv.imwrite(str(p/(Path(output_name).stem+f'-{fr}.jpg')),v[:th,:,::-1],[cv.IMWRITE_JPEG_QUALITY,94])
    finally:
        for fh,_,__ in sources:fh.close()
        video.stdin.close()
        assert video.wait()==0
    info=check(target,till-start,tw,H)
    info.update(tile_width=width,first=start+inf[0]['first'],limit=till+inf[0]['first'],seconds=time.perf_counter()-start_time,crf=quality)
    write(target.with_suffix('.json'),info)
    print('mosaic',output_name,till-start,info['width'],info['height'],info['bytes'],round(info['seconds'],2),'s',flush=True)
def master(base,p,width=448,codec='native',lo=0,hi=N):
    p.mkdir(parents=True,exist_ok=True)
    with mp.get_context('spawn').Pool(4)as pool:
        records=pool.map(dual,[(str(base),str(p),k,lo,hi,width,codec)for k in cams])
    return records
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('base');a.add_argument('path',type=Path)
    a.add_argument('--limit',type=int,default=None)
    a.add_argument('--start',type=int,default=0)
    a.add_argument('--src',type=int,default=448)
    a.add_argument('--compact',type=int,default=320)
    a.add_argument('--crf',type=int,default=30)
    a.add_argument('--name',default='all.mp4')
    a.add_argument('--mosaic',action='store_true')
    a.add_argument('--only-dual',action='store_true')
    opt=a.parse_args()
    if not opt.mosaic:
        b=Batch(opt.base)
        lo=b.offset+opt.start;hi=lo+opt.limit if opt.limit else b.n+b.offset
        master(opt.base,opt.path,opt.src,'native',lo,hi)
    if not opt.only_dual:mosaic(opt.path,opt.name,opt.compact,opt.crf,opt.limit if opt.mosaic else None,opt.start if opt.mosaic else 0)

