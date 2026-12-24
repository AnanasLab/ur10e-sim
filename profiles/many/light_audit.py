"""Audit the newly available D455 sessions without opening capture devices.

The cutoff and the two independent lighting controls are fixed. All frames
are decoded. The output MP4 is a sparse five-camera contact sheet with
a separate map back to the original PTS of each camera.
"""
from pathlib import Path
import numpy as np
import cv2 as cv
import argparse, csv, hashlib, subprocess, json, os, math
from wide_profile import save,read

VIDEOS=Path('/home/robot/chess-recordings')
SNAPS=Path('/home/robot/chess-play/runs')
CUT=['194915','200815','201620','202436','204054','212045','212258','212523']
PHOTO=['200814','201159','201620','202435','204054','212045','212257','212521']
SIDES={'left':'right','right':'left'}
VIEWS=['left','right','wrist','shoulder_down','shoulder_other']
SIZE=(320,200)
FPS=2
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as r:
        for chunk in iter(lambda:r.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def decode_info(f):
    src=json.loads(subprocess.check_output(['ffprobe','-loglevel','error','-show_entries','stream=codec_type,width,height,nb_frames,duration,r_frame_rate,codec_name','-of','json',str(f)]))['streams']
    video,=[r for r in src if r['codec_type']=='video']
    return video,[r for r in src if r['codec_type']=='audio']
def roi(a,k):
    # Same lines as the archived tools/led_time.py. Convert 640 coordinates
    # to the wider profile by the calibrated focal/principal point relation.
    assert k in SIDES
    base=np.arange(3,49)
    xx=275.-base*.337 if k=='left' else 95.+base*.218
    x=(xx[:,None]+np.arange(-16,17)[None,:])*(640/360)
    y=base[:,None]*2
    if a.shape[:2]==(800,1280):
        x=(x-319.5)/.6+639.5
        y=(y-239.5)/.6+399.5
    else:assert a.shape[:2]==(480,640)
    z=a[np.rint(y).astype(int),np.rint(x).astype(int),:].min(2)
    sig=z[:,6:-6].max(1)
    bg=np.maximum(z[:,:6].mean(1),z[:,-6:].mean(1))
    return np.array([sig.mean(),(sig-bg).mean(),(sig>=229).mean(),(sig>=245).mean()])
def stamp(a,words):
    cv.putText(a,words,(7,17),cv.FONT_HERSHEY_SIMPLEX,.445,(0,0,0),3,cv.LINE_AA)
    cv.putText(a,words,(7,17),cv.FONT_HERSHEY_SIMPLEX,.445,(245,245,245),1,cv.LINE_AA)
def thumb(a):
    w,h=SIZE
    y,x=a.shape[:2]
    s=min(w/x,h/y)
    b=cv.resize(a,(round(x*s),round(y*s)),interpolation=cv.INTER_AREA)
    u,v=(w-b.shape[1])//2,(h-b.shape[0])//2
    out=np.full((h,w,3),18,np.uint8)
    out[v:v+b.shape[0],u:u+b.shape[1]]=b
    return out
def camera_name(k):
    return SIDES.get(k,k)
def analyze_movie(f,out,events):
    k=f.stem
    info,audio=decode_info(f)
    assert info['r_frame_rate']=='15/1',info
    count=int(info.get('nb_frames',next(r['frames']for r in events if r['event']=='closed'and r['name']==k)))
    camera=next(r for r in events if r['event']=='camera' and r['name']==k)
    assert camera['profile'][:2]==[info['width'],info['height']]
    if k in SIDES:
        assert camera['serial']=={'left':'341522301364','right':'333422301701'}[k] and camera['rotated_180']
    closed=next(r for r in events if r['event']=='closed' and r['name']==k)
    with f.with_suffix('.csv').open()as cf:
        stamps=list(csv.DictReader(cf))
    writes=sum(int(t['count'])for t in stamps)
    assert writes==count==closed['frames'],(f,count,writes,closed)
    ids=[min(count-1,round(z*15/FPS))for z in range(math.ceil(count/15*FPS))]
    if len(ids)>1:ids[-1]=count-1
    picks=set(ids);frames=[];pts=[];n=0;rows=[]
    v=cv.VideoCapture(str(f),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    try:
        assert v.isOpened()
        while True:
            ok,a=v.read()
            if not ok:break
            t=v.get(cv.CAP_PROP_POS_MSEC)*.001
            assert a.shape==(info['height'],info['width'],3)
            assert abs(t-n/15)<.006,(f,n,t)
            if n in picks:
                img=thumb(a)
                stamp(img,f'{camera_name(k)}  {t:.2f} s')
                frames.append(img);pts.append(t)
            lum=cv.cvtColor(a[5::12,5::12],cv.COLOR_BGR2GRAY)
            rows.append([n,t,lum.mean(),lum.std(),*list(roi(a,k) if k in SIDES else [])])
            n+=1
    finally:
        v.release()
    assert n==count and len(ids)==len(frames),(f,n,count,len(ids),len(frames))
    data=np.array(rows)
    file=out/(f.parent.name+'-'+k+'.csv')
    np.savetxt(file,data,fmt='%.7f',delimiter=',',header='frame,pts,mean,std'+(',line,contrast,white229,white245'if k in SIDES else ''),comments='')
    x=dict(path=str(f),sha256=sha(f),size=f.stat().st_size,camera=camera_name(k),stream=k,session=f.parent.name,
          native_rate=camera['profile'],serial=camera['serial'],spec=info,audio=audio,
          frames=n,first_s=float(data[0,1]),last_s=float(data[-1,1]),end_s=n/15,samples=len(stamps),duplicates=n-len(stamps),
          sample_rate=(len(stamps)-1)/(float(stamps[-1]['monotonic_s'])-float(stamps[0]['monotonic_s'])),
          signal_csv=file.name,signal_sha256=sha(file),low_contrast_frames=int((data[:,3]<4).sum()))
    if k in SIDES:
        x.update(quantiles=np.percentile(data[:,4:],[0,5,50,95,100],axis=0).tolist(),
                 white229_frames=int((data[:,6]>=.5).sum()),white245_frames=int((data[:,7]>=.5).sum()),
                 peak_s=float(data[np.argmax(data[:,4]),1]))
    print('decoded',f.parent.name,k,n,round(x['sample_rate'],2),x.get('white229_frames'),flush=True)
    return x,frames,pts

def photos(out):
    photos=[];rows=[]
    for name in PHOTO:
        folder,=SNAPS.glob('real-20261212-'+name+'-*')
        for f in sorted(folder.glob('*.jpg')):
            a=cv.imread(str(f))
            assert a is not None
            origin=f.stem.rsplit('-',1)
            use=folder/(origin[0]+'.json')
            q=read(use) if use.is_file()else{}
            i=int(origin[1])if len(origin)==2 and origin[1].isdigit() else -1
            cams=q.get('cameras',[])
            c=cams[i]if 0<=i<len(cams)else {}
            k=c.get('camera','unknown')
            if k in SIDES:
                assert a.shape[:2]==(800,1280) and c['serial']=={'right':'341522301364','left':'333422301701'}[k]
                a=np.ascontiguousarray(a[::-1,::-1])
            pic=thumb(a)
            item=dict(path=str(f),sha256=sha(f),camera=k,serial=c.get('serial'),source_index=i,shape=a.shape,id=len(photos)+1)
            if k in SIDES:item['line']=roi(a,c['stream']).tolist()
            photos.append(item)
            stamp(pic,f"{item['id']}  {name}  {k}")
            rows.append(pic)
    for i in range(0,len(rows),12):
        imgs=rows[i:i+12]
        imgs+=[np.zeros_like(rows[0])]*(12-len(imgs))
        sheet=np.vstack([np.hstack(imgs[j:j+4])for j in range(0,12,4)])
        assert cv.imwrite(str(out/f'shots-{1+i//12}.jpg'),sheet,[cv.IMWRITE_JPEG_QUALITY,92])
    return photos
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    cv.setNumThreads(1)
    frames=0;links=[];movies=[];signatures=[]
    for status,folder in [('off','20261210-212636-game11-3442632'),('on','20261211-003656-game6-3543248')]:
        for k in ('left','right'):
            ref=VIDEOS/folder/(k+'.mp4')
            v=cv.VideoCapture(str(ref),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
            try:
                ok,a=v.read()
                assert ok
            finally:v.release()
            signatures.append(dict(path=str(ref),led=status,camera=camera_name(k),line=roi(a,k).tolist()))
            assert cv.imwrite(str(out/(status+'-'+k+'.jpg')),a,[cv.IMWRITE_JPEG_QUALITY,92])
    cmd=['ffmpeg','-hide_banner','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','960x400','-framerate',str(FPS),'-i','-',
        '-threads','1','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart','-y',str(out/'overview.mp4')]
    ff=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for session in CUT:
            folder,=VIDEOS.glob('20261212-'+session+'-*')
            events=[json.loads(line)for line in (folder/'moves.jsonl').read_text().splitlines()]
            assert events[-1]['event']=='end'
            batch={}
            for k in VIEWS:
                record,pics,times=analyze_movie(folder/(k+'.mp4'),out,events)
                batch[k]=pics,times
                record['view_start']=frames/FPS
                record['view_end']=(frames+len(pics))/FPS
                movies.append(record)
            for i in range(max(len(pics)for pics,_ in batch.values())):
                cells=[];row=dict(view_frame=frames,view_s=frames/FPS,session=session)
                for k in VIEWS:
                    pics,times=batch[k]
                    if i>=len(pics):
                        cells.append(np.zeros_like(pics[0]))
                        row[k]=None
                    else:
                        cells.append(pics[i])
                        row[k]=times[i]
                mark=np.full_like(cells[0],19)
                cv.putText(mark,'D455     12 DEC',(18,53),0,.68,(170,217,201),1,cv.LINE_AA)
                cv.putText(mark,session,(18,101),0,1.08,(245,245,245),2,cv.LINE_AA)
                cv.putText(mark,f'{i/FPS:.1f} s',(18,148),0,.8,(240,240,240),1,cv.LINE_AA)
                cells.append(mark)
                ff.stdin.write(np.vstack([np.hstack(cells[:3]),np.hstack(cells[3:])]).tobytes())
                links.append(row)
                frames+=1
    finally:
        ff.stdin.close()
        assert ff.wait()==0
    with (out/'map.csv').open('w',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=links[0].keys());writer.writeheader();writer.writerows(links)
    pic=photos(out)
    save(out/'record.json',dict(controls=signatures,overview_frames=frames,overview_fps=FPS,overview_sha256=sha(out/'overview.mp4'),
        map_sha256=sha(out/'map.csv'),movies=movies,photos=pic))
    print('checked',len(movies),'videos',sum(x['frames']for x in movies),'decoded frames',sum(bool(x['audio'])for x in movies),'audio tracks',len(pic),'photos',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    import fcntl
    folder=p.parse_args().out
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'analysis.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not (folder/'record.json').is_file():main(folder)
        else:
            assert sha(folder/'overview.mp4')==read(folder/'record.json')['overview_sha256']
            print('Existing coverage verified')
