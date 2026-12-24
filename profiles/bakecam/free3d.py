from free import *
import time
from sorbonne.surround import detached
def run():
    proof=ROOT/'runs/free'
    rr=Renderer(SimpleNamespace(cfg=cfg,quality=cfg.quality,led=False))
    l,t,o=pose(15195)
    try:
        rr.reset(specs);rr.device.kit.call('gfx_bake_context','baked')
        h=Hybrid(cfg,specs,rr.responses);c=h.c
        for i in range(75):
            t['wrist']=camera(i/74)
            if i==0:
                for _ in range(8):rr.capture(l,t,o)
            np.save(proof/f'bare{i}.npy',rr.capture(l,t,o)[1]['wrist'])
        rr.close();rr=None
        near=h.xyz,h.cloud,h.ind,h.sky
        g=np.load(ART/'surround/field.npy')
        g=g[detached(g[:,:3],.082)]
        full=(np.ascontiguousarray(g[:,:3]),c.buffer(g),c.buffer(reserve=4*len(g)),c.texture_array((2,2,6),4,bytes(96)))
        report={}
        frames=[np.load(proof/f'bare{i}.npy')for i in range(75)]
        for rep in range(3):
            for m in (('hybrid','full') if rep!=1 else ('full','hybrid')):
                h.xyz,h.cloud,h.ind,h.sky=near if m=='hybrid' else full
                stats=report.setdefault(m,dict(splats=len(h.xyz),times=[],mae=[]))
                for i in list(range(8))+list(range(75)):
                    t['wrist']=camera(i/74)
                    a=time.perf_counter()
                    r,_=h.draw(l,t,o,{'wrist':frames[i]})
                    dt=(time.perf_counter()-a)*1000
                    stats['times'].append(dt)
                    if rep==0:
                        mask=cv.compare(h.mask.get('wrist'),0,cv.CMP_EQ)
                        ref=np.load(proof/f'live{i}.npy')
                        im=r['hybrid']['wrist']
                        if m=='full':
                            np.save(proof/f'full{i}.npy',im)
                            if i in (0,37,74):thumb('freefull'+str(i),im)
                        stats['mae'].append(float(np.mean(cv.mean(cv.absdiff(im,ref),mask=mask)[:3])))
                stats['times'][-83:]=stats['times'][-75:]
                if rep==0:stats['mae']=stats['mae'][8:]
        for m,v in report.items():print(m,len(v['times']),np.median(v['times']),np.mean(v['mae']),flush=True)
        write(ROOT/'reports/free3d.json',report)
        h.close()
    finally:
        if rr:rr.close()
    p=sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1280x720','-pix_fmt','rgb24','-r','15','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-preset','veryfast','-crf','16','-threads','3','-g','15','-movflags','+faststart',str(ROOT/'media/free-full.mp4')],stdin=sp.PIPE)
    for i in range(75):p.stdin.write(np.load(proof/f'full{i}.npy'))
    p.stdin.close();assert p.wait()==0
if __name__=='__main__':run()
