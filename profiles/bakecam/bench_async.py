from replay import *
from stream import Stream
from sorbonne.render import Renderer
import time,subprocess
cv.setNumThreads(1)
clock=time.perf_counter
rr=Renderer(SimpleNamespace(cfg=cfg,quality=cfg.quality,led=False))
poses=[pose(i)for i in range(24053,24105)]
def monitor():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu,power.draw','--format=csv,noheader']).decode().strip()
try:
    h=Stream(cfg,specs,rr.responses)
    rr.reset(specs)
    report=dict(streams={k:RIG[k]['size'] for k in keys},mode=cfg.quality,poses=[24053,24104],warmup=12,physics=False,blocks=[])
    for j in range(3):
        for mode in (('live','hybrid')if j!=1 else ('hybrid','live')):
            rr.device.kit.call('gfx_bake_context','live' if mode=='live' else 'baked')
            print(j,mode,monitor(),flush=True)
            samples=[]
            for l,t,o in poses:
                a=clock()
                if mode=='hybrid':h.begin(l,t,o)
                raw,f,times=rr.capture(l,t,o)
                b=clock()
                if mode=='hybrid':f=h.finish(f)
                c=clock()
                samples.append([1000*(b-a),1000*(c-b),1000*(c-a)])
            obs=np.array(samples[12:])
            print('capture+post=total',np.round(np.median(obs,0),2),flush=True)
            report['blocks'].append(dict(rep=j,mode=mode,values_ms=obs.tolist(),gpu=monitor()))
    for mode in ('live','hybrid'):
        x=np.concatenate([b['values_ms'] for b in report['blocks'] if b['mode']==mode])
        report[mode]=dict(n=len(x),median=np.median(x,axis=0).tolist(),p95=np.percentile(x,95,axis=0).tolist(),mean=np.mean(x,axis=0).tolist())
    write(ROOT/'reports/async.json',report)
    h.close()
finally:rr.close()
