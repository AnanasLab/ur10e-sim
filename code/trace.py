"""Run one recorded movement through the public Env and save compact controls."""
from sorbonne import Config,Env
from sorbonne.paths import ROOT, ART,read
import numpy as np,sys,json
from pathlib import Path
from PIL import Image
engine,mode,out=sys.argv[1:]
dest=Path(out);dest.mkdir(exist_ok=True,parents=True)
cfg=Config(engine=engine,chess=True,quality=mode,seed=1209,led=True)
data=read(ART/'replay.json')
trace=[];colors=[]
with Env(cfg)as env:
    obs,info=env.reset(options=data['initial'])
    for j in range(16):
        if j:obs,_,_,_,info=env.step(data['actions'][j-1])
        assert obs['tick']==16*j and obs['frame_id']==j
        assert all(m['tick']==j*16 for m in obs['frames'].values())
        trace.append(dict(links=list(env.links.values()),cameras=list(env.cams.values()),
            objects=[info['objects'][k]['pose']for k in sorted(info['objects'])],q=obs['q'],grip=obs['gap_m']))
        if mode!='off':
            colors.append([np.mean(obs['rgb'][k]) for k in cfg.cameras])
            if j in (0,8,15):
                for k,v in obs['rgb'].items():
                    assert v.std()>8
                    Image.fromarray(v).save(dest/(k+'-'+str(j)+'.jpg'),quality=92)
    if mode!='off':assert np.min(np.ptp(colors,axis=0))>0.
    print(str(ROOT),engine,mode,'trace',len(trace),flush=True)
np.savez(dest/'trace.npz',**{k:np.array([t[k]for t in trace])for k in trace[0]})
