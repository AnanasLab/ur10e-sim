"""Inspect every raw stream and official cut. Only works with offline files."""
from source6 import *
import cv2 as cv
import subprocess as sp, multiprocessing as mp
root=Path("survey")
def led(a,stream):
    y=np.arange(3,49)
    xx=275.-y*.337 if stream=='left' else 95.+y*.218
    x=(xx[:,None]+np.arange(-16,17)[None,:])*(640/360)
    x=(x-319.5)/.6+639.5
    y=(y[:,None]*2-239.5)/.6+399.5
    vals=a[np.rint(y).astype(int),np.rint(x).astype(int)].min(2)
    sig=vals[:,6:-6].max(1)
    bg=np.maximum(vals[:,:6].mean(1),vals[:,-6:].mean(1))
    return [sig.mean(),(sig-bg).mean(),(sig>=229).mean(),(sig>=245).mean()]
def inspect(item):
    i,k=item
    cv.setNumThreads(1)
    view='draft' if k=='draft' else names[k]
    pref=f'{i}-{k}'
    m=src[i]
    a,b=e['ranges'][i]
    times,bound=stamps(m)
    if view=='draft':
        path=Path('dailies')/f'pass{i}.mp4'
        assert path.exists()
        n=b-a
        w,h=1280,760
    else:
        path=m/(view+'.mp4')
        ev=jl(m/'moves.jsonl')
        cam=next(s for s in ev if s['event']=='camera' and s['name']==view)
        assert cam['serial']==serials[list(names).index(k)] and cam['rotated_180']==(k in ('left','right'))
        n=next(s['frames'] for s in ev if s['event']=='closed'and s['name']==view)
        assert n==len(times[k]) and n>=b
        w,h=sizes[k]
    ff=json.loads(sp.check_output(['ffprobe','-v','error','-show_entries','stream=codec_type,codec_name,width,height,r_frame_rate,duration','-of','json',str(path)]))['streams']
    assert ff[0]['width']==w and ff[0]['height']==h and ff[0]['r_frame_rate']=='15/1'
    v=cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    assert v.isOpened()
    count=0
    vals=[]
    dst=root/pref
    dst.mkdir(exist_ok=True,parents=True)
    inp=(k!='draft')
    grids=[k]if inp else cams
    z={u:np.lib.format.open_memmap(root/f"{i}-{'src' if inp else 'sim'}-{u}.npy",mode='w+',shape=(b-a,(90 if u in cams[:2]else 100),160),dtype='u1')for u in grids}
    poses=set([0,180,209,240,b-a-1,(b-a)//2])
    while True:
        ok,r=v.read()
        if not ok:break
        assert r.shape[:2]==(h,w)
        ts=v.get(cv.CAP_PROP_POS_MSEC)*.001
        assert abs(count/15-ts)<.008,(count,ts)
        j=count-a if inp else count
        if 0<=j<b-a:
            if inp:
                z[k][j]=cv.cvtColor(cv.resize(r,z[k].shape[2:0:-1],interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                if j in poses:assert cv.imwrite(str(dst/(str(j)+'.jpg')),cv.resize(r,(640,round(640*h/w)),interpolation=cv.INTER_AREA),[cv.IMWRITE_JPEG_QUALITY,94])
                if j%45==0:assert cv.imwrite(str(dst/('p%06d.jpg'%j)),cv.resize(r,(256,round(256*h/w)),interpolation=cv.INTER_AREA),[cv.IMWRITE_JPEG_QUALITY,89])
            else:
                s=cv.cvtColor(cv.resize(r,(320,190),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                for u,(x,y) in zip(cams,[(0,0),(160,0),(0,90),(160,90)]):
                    z[u][j]=s[y:y+z[u].shape[1],x:x+160]
        if inp:
            lum=cv.cvtColor(r[5::12,5::12],cv.COLOR_BGR2GRAY)
            vals.append([count,ts,float(times[k][count]),lum.mean(),lum.std(),*(led(r,view) if k in cams[2:]else [])])
        count+=1
    v.release()
    assert count==n,(path,count,n)
    rec=dict(session=i,camera=k,stream=view,path=str(path),sha256=sha(path),frames=n,used=b-a,ff=ff)
    if inp:
        x=np.array(vals)
        rec.update(serial=cam['serial'],time0_bound_ms=bound,repeat=int((np.diff(x[a:b,2])==0).sum()),brightness=np.percentile(x[a:b,3],[0,5,50,95,100]),near_flat=int(np.sum(x[a:b,4]<4)))
        np.savetxt(root/(pref+'.csv'),x,delimiter=',',fmt='%.7f',header='frame,pts,exposure_arrival,mean,std'+(',line,contrast,white229,white245'if k in cams[2:]else ''),comments='')
        if k in cams[2:]:
            rec.update(line=np.percentile(x[a:b,5:],[0,5,50,95,100],axis=0),saturated=int((x[a:b,7]>=.5).sum()))
    print(i,k,n,rec.get('repeat'),rec.get('saturated'),flush=True)
    write(dst/'ref.json',rec)
    return rec
def combine():
    records=[load(root/f'{i}-{k}'/'ref.json')for i in range(3)for k in [*names,'draft']]
    write(root/'record.json',records)
    stream=sp.Popen('ffmpeg -loglevel error -nostdin -y -f rawvideo -pix_fmt bgr24 -s 768x480 -r 2 -i - -an -pix_fmt yuv420p -threads 3 -crf 21 -movflags +faststart'.split()+[str(root/'survey.mp4')],stdin=sp.PIPE)
    cells=[]
    base=0;grabs=[]
    for i,(a,b)in enumerate(e['ranges']):
        for j in range(0,b-a,45):
            plate=np.zeros((480,768,3),'u1')
            for k,(x,y) in zip(names,[(0,0),(256,0),(0,160),(256,160),(512,155)]):
                img=cv.imread(str(root/f'{i}-{k}'/('p%06d.jpg'%j)))
                plate[y:y+len(img),x:x+256]=img
            cv.putText(plate,'GAME 6 / '+str(i+1),(531,62),0,0.66,(204,237,238),1,cv.LINE_AA)
            cv.putText(plate,f'{(j+base)/15:.1f} s',(531,94),0,0.59,(161,217,247),1,cv.LINE_AA)
            for k,u in enumerate(cams[:2]):
                img=cv.imread(str(root/f'{i}-{u}'/('p%06d.jpg'%j)))
                cut=cv.resize(img[0:108,64:210],(180,132))
                plate[340:472,k*182:k*182+180]=cut
            for k,u in enumerate(cams[2:]):
                img=cv.imread(str(root/f'{i}-{u}'/('p%06d.jpg'%j)))
                cut=cv.resize(img[:60,40:202],(200,111))
                plate[355:466,366+k*201:566+k*201]=cut
            stream.stdin.write(plate)
            if j%900==0:
                grabs.append(cv.resize(plate[:320,:512],(352,220),interpolation=cv.INTER_AREA))
                cv.putText(grabs[-1],f'{i+1} / {j/15:.0f}',(6,16),0,.43,(78,250,218),1,cv.LINE_AA)
            cells.append(dict(id=len(cells),session=i,frame=base+j,source_frame=j+a))
        base+=b-a
    stream.stdin.close();assert stream.wait()==0
    write(root/'frames.json',cells)
    for j in range(0,len(grabs),9):
        g=grabs[j:j+9]
        g.extend([np.zeros_like(g[0])]*(9-len(g)))
        assert cv.imwrite(str(root/f'contact{j}.jpg'),np.vstack([np.hstack(g[i:i+3])for i in range(0,9,3)]),[cv.IMWRITE_JPEG_QUALITY,89])
    print('checked',len(records),sum(r['frames']for r in records),'counts',len(cells),'survey samples',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:
        with mp.get_context('spawn').Pool(12)as pool:
            list(pool.imap_unordered(inspect,[(i,k) for i in [1,2,0] for k in [*names,'draft']]))
    combine()
