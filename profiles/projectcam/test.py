from replay import *
from stream import Stream
import json
Z=Path(os.environ['Z'])
W=Path(os.environ['W'])
assert ROOT==W
tests={k:read(Z/f'reports/{k}.json') for k in ('scan','free')}
def frame(mode,i):
    l,t,o=pose(15195)
    k='wrist'
    if mode in ('scan','free'):
        d=tests[mode][i]
        if mode=='scan':
            l=last(fk(np.array(d['q']),0));t=cameras(l)
            assert np.max(abs(t[k]-np.array(d['T'])))<1.e-7
        else:t[k]=np.array(d['T'])
        f=np.load(Z/f'runs/{mode}/bare{i}.npy')
    else:
        k=mode;l,t,o=pose(i,k)
        f=np.load(Z/f'runs/check/{k}-{i}-bare.npy')
    return l,t,o,k,f
def render(s,mode,i):
    l,t,o,k,f=frame(mode,i)
    s.h.active=(k,)
    s.begin(l,t,o)
    g=s.finish({k:f})[k]
    return g
def test():
    s=Stream(cfg,specs,{k:optics(k) for k in keys})
    try:
        for mode,ids in [('scan',[12,28,44,74]),('free',[0,74]),('shoulder_down',[24060,24078,24109]),('left',[15100]),('right',[15100])]:
            for i in ids:
                a=render(s,mode,i)
                thumb(mode+str(i),a);save(W/f'proof/big-{mode}{i}.jpg',a)
    finally:s.close()
if __name__=='__main__':test()
