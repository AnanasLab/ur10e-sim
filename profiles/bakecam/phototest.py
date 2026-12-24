from score import *
from media import encode,out
from stream import Stream
from sorbonne import Env
import os
def evaluate():
    h=Stream(cfg,specs,{k:optics(k) for k in keys},mode='photo')
    detail=read(ROOT/'reports/detail.json')
    report=read(ROOT/'reports/quality.json')
    try:
        for k in keys:
            h.h.active=(k,)
            for row in detail:
                if row['k']!=k:continue
                i=row['i'];raw=frame(k,i,'bare')
                l,t,o=pose(i,k);assert h.supported(t)
                h.begin(l,t,o)
                a=h.finish({k:raw})[k]
                m=frame(k,i,'mask')
                assert cv.norm(cv.absdiff(a,raw),cv.NORM_INF,mask=m)==0
                row['photo']=stats(a,frame(k,i,'ref'),m)
                if k=='shoulder_down':
                    np.save(dest/f'{k}-{i}-photo.npy',a)
                    if i in (24060,24078,24109,13500,15100,25860):
                        thumb('photo'+str(i)+'t',a)
                    if i in (24060,24109):save(out/f'photo-{i}.jpg',a,97)
            print(k,'ok',flush=True)
    finally:h.close()
    for sub,group in [('all',indices),('clip',clip),('spread',sample)]:
        for k in (*keys,'all'):
            rows=[r for r in detail if r['i']in group and (r['k']==k or k=='all')]
            w=np.array([[r['n'],r['bg'],r['n']-r['bg']] for r in rows])
            report[sub][k]['photo']=[round(float(a),4) if b else None for a,b in zip((np.array([r['photo'] for r in rows])*w).sum(axis=0)/np.maximum(1,w.sum(axis=0)),w.sum(axis=0))]
    mon=report['monitor']
    for d in mon['details']:
        i=d['i']; H=local(i)
        d['photo']=cc(crop(frame('shoulder_down',i,'photo'),H),crop(frame('shoulder_down',i,'ref'),H),14)
    mon['photo']=float(np.median([d['photo'][0]for d in mon['details']]))
    print('monitor',mon['photo'],'shoulder',report['all']['shoulder_down'],'all',report['all']['all'],flush=True)
    write(ROOT/'reports/detail.json',detail)
    write(ROOT/'reports/quality.json',report)
    encode(('shoulder_down','photo'))
def step():
    os.environ['SORBONNE_BG']='photo'
    with Env(cfg) as e:
        ob,_=e.reset(seed=5)
        assert e.renderer.background_active
        dt=[]
        for i in range(-10,90):
            q=Q0.copy();q[0]+=.15*np.sin(i*2*np.pi/45)
            before=time.perf_counter()
            ob,*_=e.step(dict(q=q))
            if i>=0:dt.append(1000*(time.perf_counter()-before))
            assert e.renderer.background_active
        print('photo step',len(dt),np.median(dt),np.percentile(dt,95))
        write(ROOT/'reports/photostep.json',dt)
if __name__=='__main__':evaluate();step()
