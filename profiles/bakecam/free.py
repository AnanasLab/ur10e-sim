"""Diagnostic only. A virtual camera with wrist intrinsics moves independently of the arm."""
from replay import *
from hybrid import Hybrid
from sorbonne.render import Renderer
import subprocess as sp
cv.setNumThreads(2)
cfg=Config(engine='isaac',quality='rtx-speed',chess=True,cameras=('wrist',))
def camera(s):
    # Smooth 40 cm horizontal baseline. Keep the rig and robot fixed.
    t=np.eye(4);u=.5-.5*np.cos(s*np.pi)
    origin=np.array([-.51+.40*u,-.325,.46])
    focus=np.array([-.41,-1.23,.07])
    z=focus-origin;z/=np.linalg.norm(z)
    x=np.cross(z,[0,0,1]);x/=np.linalg.norm(x)
    t[:3,:3]=np.column_stack([x,np.cross(z,x),z]);t[:3,3]=origin
    return t
def make():
    rr=Renderer(SimpleNamespace(cfg=cfg,quality=cfg.quality,led=False))
    l,t,o=pose(15195)
    proof=ROOT/'runs/free';proof.mkdir(exist_ok=True)
    stats=[]
    try:
        h=Hybrid(cfg,specs,rr.responses)
        rr.reset(specs)
        for mode in ('live','hybrid'):
            rr.device.kit.call('gfx_bake_context','baked' if mode=='hybrid' else 'live')
            for i in range(75):
                t['wrist']=camera(i/74)
                if i==0:
                    for _ in range(8):rr.capture(l,t,o)
                f=rr.capture(l,t,o)[1]
                if mode=='hybrid':
                    r,m=h.draw(l,t,o,f,labels=True)
                    im=r[mode]['wrist'];bg=cv.compare(m['wrist'],0,cv.CMP_EQ)
                    base=np.load(proof/f'live{i}.npy')
                    d=cv.absdiff(im,base)
                    stats.append(dict(i=i,T=t['wrist'].tolist(),bg=float(np.mean(bg>0)),mae_to_rtx=float(np.mean(cv.mean(d,mask=bg)[:3]))))
                else:im=f['wrist']
                np.save(proof/f'{mode}{i}.npy',im)
                if i in (0,37,74):thumb('free'+mode+str(i),im)
            print(mode,flush=True)
        h.close()
    finally:rr.close()
    write(ROOT/'reports/free.json',stats)
    print(np.mean([d['bg']for d in stats]),np.mean([d['mae_to_rtx']for d in stats]))
    for mode in ('live','hybrid'):
        name=ROOT/'media'/f'free-{mode}.mp4'
        p=sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1280x720','-pix_fmt','rgb24','-r','15','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-preset','veryfast','-crf','16','-threads','3','-g','15','-movflags','+faststart',str(name)],stdin=sp.PIPE)
        for i in range(75):p.stdin.write(np.load(proof/f'{mode}{i}.npy'))
        p.stdin.close();assert p.wait()==0
if __name__=='__main__':make()
