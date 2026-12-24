"""Forward-kinematic inspection view inside simulation. No camera offsets or hardware IO."""
from replay import *
from hybrid import Hybrid
from sorbonne.render import Renderer
import subprocess as sp
cv.setNumThreads(2)
cfg=Config(engine='isaac',quality='rtx-speed',chess=True,cameras=('wrist','left'))
def ease(x):return .5-.5*np.cos(np.clip(x,0,1)*np.pi)
def scan(i):
    q=Q0.copy()
    q[3]-=.94*ease(i/28)+.24*ease((i-28)/34)
    q[4]-=.56*ease(i/28)-.90*ease((i-28)/46)
    q[5]+=.26*ease(i/28)
    check(q,0)
    links=last(fk(q,0))
    return q,links,cameras(links)
def make():
    rr=Renderer(SimpleNamespace(cfg=cfg,quality=cfg.quality,led=False))
    _,_,o=pose(15195)
    proof=ROOT/'runs/scan';proof.mkdir(exist_ok=True)
    stats=[]
    try:
        rr.reset(specs)
        for mode in ('live','hybrid','full'):
            rr.device.kit.call('gfx_bake_context','baked' if mode!='live' else 'live')
            if mode!='live':
                h=Hybrid(cfg,specs,rr.responses,full_wrist=mode=='full')
                h.active=('wrist',)
            for i in range(75):
                q,l,t=scan(i)
                if i==0:
                    for _ in range(8):rr.capture(l,t,o)
                if mode!='full':f=rr.capture(l,t,o)[1]
                if mode=='hybrid':
                    np.save(proof/f'bare{i}.npy',f['wrist'])
                if mode=='full':f={'wrist':np.load(proof/f'bare{i}.npy')}
                if mode!='live':
                    r,m=h.draw(l,t,o,f,labels=True)
                    im=r['hybrid']['wrist'];bg=cv.compare(m['wrist'],0,cv.CMP_EQ)
                    base=np.load(proof/f'live{i}.npy')
                    d=cv.absdiff(im,base)
                    stats[i][mode]=float(np.mean(cv.mean(d,mask=bg)[:3]))
                    stats[i]['bg']=float(np.mean(bg>0))
                else:
                    im=f['wrist']
                    np.save(proof/f'side{i}.npy',f['left'])
                    stats.append(dict(i=i,q=q.tolist(),T=t['wrist'].tolist()))
                np.save(proof/f'{mode}{i}.npy',im)
                if i in (0,28,44,74):
                    thumb('scan'+mode+str(i),im)
                    if mode=='live':thumb('scanside'+str(i),f['left'])
            if mode!='live':h.close()
            print(mode,flush=True)
    finally:rr.close()
    write(ROOT/'reports/scan.json',stats)
    for k in ('bg','full','hybrid'):print(k,np.mean([d[k]for d in stats[28:]]),flush=True)
    for mode in ('live','hybrid','full','side'):
        name=ROOT/'media'/f'scan-{mode}.mp4'
        p=sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1280x800' if mode=='side' else '1280x720','-pix_fmt','rgb24','-r','15','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-preset','veryfast','-crf','16','-threads','3','-g','15','-movflags','+faststart',str(name)],stdin=sp.PIPE)
        for i in range(75):p.stdin.write(np.load(proof/f'{mode}{i}.npy'))
        p.stdin.close();assert p.wait()==0
if __name__=='__main__':make()
