"""Independent comparison of the extracted Sensor+physics paths against the published metrics and saved trajectory."""
from pathlib import Path
import numpy as np
from sorbonne.paths import ROOT, RESULT, read, write
from sorbonne import CAMERAS
from tests.benchmark import equal
from tools.verification import tab
import csv, sys
target=Path(sys.argv[1]).resolve()
assert target.is_relative_to(ROOT/'cache')
extracted=target/'results'
profiles={'mujoco':('off','studio','mj'),'isaac':('off','studio','rtx-speed')}
rows=[];samples=[];refs=[]
for e,modes in profiles.items():
    for m in modes:
        a=RESULT/'bench'/e/m
        b=extracted/'bench'/e/m
        ra,rb=read(a/'metrics.json'),read(b/'metrics.json')
        assert ra['names']==rb['names']
        assert all(ra[k]==rb[k]for k in ('cfg','steps','repeats','holdout','warmup'))
        x=np.load(a/'trajectory.npy',allow_pickle=False)
        y=np.load(b/'trajectory.npy',allow_pickle=False)
        assert x.shape==y.shape==(6,15,34,22)
        d=equal(y,x)
        assert d['pose_max']<2.e-6 and d['velocity_max']<2.e-5,(e,m,d)
        assert not rb['done']['children']
        for k in ('static','motion'):
            s=rb['statistics'][k]
            t=ra['statistics'][k]
            assert s['n']==t['n']==45
            loops=[v['loop_ms']for v in rb['trial']if v['kind']==k]
            assert len(loops)==3
            metrics=dict(engine=e,mode=m,kind=k,steps=45,timely=s['step_pass'],p50_ms=s['full']['p50'],p95_ms=s['full']['p95'],
                         original_p50_ms=t['full']['p50'],original_p95_ms=t['full']['p95'],ready_ms=s['ready']['p50'],ready_p95_ms=s['ready']['p95'],
                         median15_ms=s['loop']['p50'],count15_le_1s=sum(v<=1000 for v in loops),
                         sec1_ms=loops[0],sec2_ms=loops[1],sec3_ms=loops[2],**d)
            if m!='off':
                errors=[]
                for idx in (range(1,16) if k=='motion'else [1]):
                    file=f'{idx:02d}.npz'
                    with np.load(a/k/file,allow_pickle=False)as v,np.load(b/k/file,allow_pickle=False)as w:
                        assert np.array_equal(v['q'],w['q'])
                        assert v['time_s']==w['time_s'] and v['frame_id']==w['frame_id']
                        for cam in CAMERAS:
                            p='pose_'+cam
                            assert np.array_equal(v[p],w[p]),(cam,e,m,idx)
                            for raw in (False,True):
                                key='raw_'+cam if raw else cam
                                arr1,arr2=v[key],w[key]
                                assert arr1.dtype==arr2.dtype=='uint8'and arr1.shape==arr2.shape
                                err=np.abs(arr1.astype('i2')-arr2)
                                mean=float(err.mean())
                                assert np.std(arr2)>8 and mean<8.,(e,m,k,idx,key,mean)
                                errors.append(mean)
                                samples.append(dict(engine=e,mode=m,kind=k,step=idx,camera=cam,raw=raw,mae=mean,max=int(err.max())))
                metrics['worst_mae']=max(errors)
                metrics['mean_mae']=float(np.mean(errors))
            rows.append(metrics)
            if k=='motion':print(e,m,round(metrics['p50_ms'],2),round(metrics['p95_ms'],2),metrics['timely'],metrics['count15_le_1s'],round(metrics.get('worst_mae',0.),4))
assert len(rows)==12 and len(samples)==512
tab('release-speed.csv',rows)
tab('release-motion.csv',samples)
print('Rows',len(rows),'compared RGB arrays',len(samples))

