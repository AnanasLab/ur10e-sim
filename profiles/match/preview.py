"""First full-rate multi-view alignment pass using the raw pose log and the most recent observed chess position."""
from source6 import *
import cv2 as cv
from sorbonne.model import fk, cameras, objects, CAMERAS
from tools.scenarios import pose_for
import subprocess as sp
def run():
    cfg,render=setup()
    start=time.monotonic()
    out=Path('dailies')
    out.mkdir(exist_ok=True)
    total=0
    for part,((a,b),m,r)in enumerate(zip(e['ranges'],src,runs)):
        events=jl(r/'events.jsonl')
        z=domain(m)
        samples=[p for p in events if p['event']=='telemetry']
        times=np.array([p['time']-z for p in samples])
        tt=np.arange(a,b)/15
        q=np.stack([np.interp(tt,times,col) for col in np.array([p['q']for p in samples]).T],1)
        gr=[p for p in events if 'POS'in p]
        pre=np.interp(tt,[p['time']-z for p in gr],[p['POS']for p in gr])
        links=fk(q,pre)
        snaps=sorted(r.glob('[0-9]*.json'))
        starts=[int(f.stem)/1e9-z for f in snaps]
        lastidx=-1
        enc=sp.Popen('ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s 1280x760 -r 15 -i - -an -threads 3 -c:v libx264 -preset veryfast -crf 19 -g 30 -pix_fmt yuv420p'.split()+[str(out/f'pass{part}.mp4')],stdin=sp.PIPE)
        tile=np.zeros((760,1280,3),'u1')
        for i,t in enumerate(tt):
            j=max(0,np.searchsorted(starts,t)-1)
            if j!=lastidx:
                d=load(snaps[j])
                opts=pose_for(dict(d,stock=[]))
                if d.get('pressed') in ('left','right'):opts['clock_pressed']=d['pressed']
                spec=objects(cfg,opts)
                render.reset(spec)
                lastidx=j
            f={k:v[i]for k,v in links.items()}
            rgb=render.capture(f,cameras(f),spec)[1]
            for k,(x,y) in zip(CAMERAS,[(0,0),(640,0),(0,360),(640,360)]):
                zimg=cv.resize(rgb[k],(640,360 if y==0 else 400),interpolation=cv.INTER_AREA)
                tile[y:y+zimg.shape[0],x:x+640]=zimg
            enc.stdin.write(tile)
            if total in (0,209,397) or total%1500==0:
                cv.imwrite(str(out/f'{total}.jpg'),tile[:,:,::-1])
                print('frame',total,'seconds',round(time.monotonic()-start,2),flush=True)
            total+=1
        enc.stdin.close()
        assert enc.wait()==0
    render.close()
    assert total==e['frames']
    print('Rendered',total,'sets',time.monotonic()-start,flush=True)
if __name__=='__main__':run()
