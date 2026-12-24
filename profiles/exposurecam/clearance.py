"""Only read robot state and validate a single base rotation offline."""
import os,json,numpy as np
from pathlib import Path
from basketball_policy import robot
from basketball_policy.model import Scene,fk,pose
from basketball_policy.pinch import gap
from hardware import Plan
def check_sweep(r,turn=-30.):
    q=r['q']
    robot.verify(r,q,np.array([0,0,.2405,0,0,0]))
    assert np.max(np.abs(np.degrees(q)-[74.635,-95.383,93.836,-88.126,-89.562,-18.261]))<.15
    a=Scene()
    b=Plan()
    print('world shapes',len(a.world),len(b.scene.world),flush=True)
    stats=[]
    for ang in np.linspace(0,turn,round(abs(turn)*5)+1):
        p=q.copy();p[0]+=np.deg2rad(ang)
        assert gap(p)>33
        vals=[]
        for width in [.14,.125,.10]:
            vals.append(a.validate(p,width,np.array([0.,0.,-2.,.01])))
        for pre in (3,55,120,213):
            b.pre=pre
            vals.append(b.sample(p,'scan'))
        x=fk(p)[0]@pose(r['offset'])
        stats.append((ang,min(vals),*x[:3,3]))
    print('minimum',min(v[1] for v in stats),'path',np.array(stats)[::25].round(4),'end',stats[-1],flush=True)
    return stats
if __name__=='__main__':
    robot.ready()
    r=robot.state()
    print('current',np.degrees(r['q']),r['tcp'],flush=True)
    stats=check_sweep(r)
    (Path(os.environ['W'])/'reports/sweep.json').write_text(json.dumps(dict(path=stats,q=r['q'].tolist(),offset=r['offset'].tolist())))
