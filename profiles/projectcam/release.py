"""Render at sensor resolution. Real footage enters only the error computation."""
from test import *
import subprocess as sp,time
cv.setNumThreads(2)
out=W/'media'
indices=list(range(24052,24127))
sample=sorted(set([15100]+np.linspace(13500,25860,24).round().astype(int).tolist()))
def enc(mode,label):
    k='wrist' if mode in tests else mode
    w,h=RIG[k]['size']
    name=out/f'{mode}-{label}.mp4'
    return sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt','rgb24','-r','15','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-preset','veryfast','-crf','15','-threads','3','-g','15','-movflags','+faststart',str(name)],stdin=sp.PIPE)
def release():
    s=Stream(cfg,specs,{k:optics(k) for k in keys})
    def labels(k):return s.h.mask.get(k)
    report={};detail=[];leak=0
    try:
        for mode in ('scan','shoulder_down','free','left','right','wrist'):
            rows=[]
            for stage,label in enumerate(['photo','mesh']):
                p=enc(mode,label)
                ids=list(range(75)) if mode in tests else (indices+sample if not stage else indices)
                grid=[]
                for j,i in enumerate(ids):
                    l,t,o,k,f=frame(mode,i)
                    if stage:
                        result=f
                    else:
                        s.h.active=(k,)
                        s.begin(l,t,o)
                        result=s.finish({k:f})[k]
                        mask=s.pool.submit(labels,k).result()
                        diff=cv.norm(cv.absdiff(result,f),cv.NORM_INF,mask=mask)
                        leak=max(leak,float(diff))
                        assert diff==0,(mode,i,diff)
                    if j<75:
                        p.stdin.write(result)
                        if j in (0,10,19,28,37,48,58,66,74):
                            grid.append(cv.resize(result,(320,190),interpolation=cv.INTER_AREA))
                        if j in (0,8,28,40,57,74) and not stage:
                            save(out/f'{mode}-{j}.jpg',result,97)
                    if not stage:
                        b=cv.compare(mask,0,cv.CMP_EQ)
                        row=dict(mode=mode,i=int(i),n=int(mask.size),b=cv.countNonZero(b))
                        if mode not in tests:
                            path=Z/f'runs/check/{mode}-{i}-'
                            real=np.load(str(path)+'ref.npy')
                            baseline=np.load(str(path)+'live.npy')
                            for m,r in [('project',result),('live',baseline)]:
                                d=cv.absdiff(real,r)
                                row[m]=[float(np.mean(cv.mean(d,mask=z)[:3]))for z in (None,b,mask)]
                        rows.append(row);detail.append(row)
                p.stdin.close();assert p.wait()==0
                save(W/'proof'/f'{mode}-{label}.jpg',np.vstack([np.hstack(grid[j:j+3]) for j in (0,3,6)]),89)
                print(mode,label,len(ids),flush=True)
            report[mode]=sum(r['b']for r in rows)/sum(r['n']for r in rows)
    finally:s.close()
    aggr={}
    for k in (*keys,'all'):
        rows=[r for r in detail if r['mode'] in keys and (k=='all' or r['mode']==k)]
        w=np.array([[r['n'],r['b'],r['n']-r['b']]for r in rows])
        aggr[k]={m:np.average([r[m]for r in rows],axis=0,weights=w).tolist()for m in ('live','project')}
    write(W/'reports/quality.json',dict(background_pixel_fraction=report,stats=aggr,leak=leak,detail=detail))
    print('foreground max difference',leak,'quality',aggr,flush=True)
    for name in sorted(out.glob('*.mp4')):
        cap=cv.VideoCapture(str(name));n=0
        while cap.grab():n+=1
        assert n==75 and cap.get(cv.CAP_PROP_FPS)==15
        cap.release()
    print('media ok')
if __name__=='__main__':release()
