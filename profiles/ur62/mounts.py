"""Preserve non-mesh camera hardware in renderers that consume triangle lists."""
from pathlib import Path
import pickle, json, os, sys, shutil, hashlib
import numpy as np
from pxr import Usd, UsdGeom
D=Path(sys.argv[1]).resolve()
assert (D/'BUILDING').exists()
s=Usd.Stage.Open(str(D/'source/Isaac/PhysicalChess.usdc'))
f=D/'artifacts/visual.pkl'
records=[r for r in pickle.load(f.open('rb')) if r['material']!='RigAdapter']
c=UsdGeom.XformCache()
def xf(p):return np.array(c.GetLocalToWorldTransform(p)).T.copy()
count=0
for p in Usd.PrimRange(s.GetPrimAtPath('/World/UR10e')):
    if not p.IsA(UsdGeom.Cube):continue
    m=UsdGeom.Cube(p)
    if m.ComputeVisibility()=='invisible' or m.ComputePurpose() not in ('default','render'):continue
    path=str(p.GetPath());k=path.split('/')[3]
    assert not any(r['path']==path for r in records)
    t=np.linalg.inv(xf(s.GetPrimAtPath('/World/UR10e/'+k)))@xf(p)
    h=m.GetSizeAttr().Get()/2
    pts=[]
    for axis in range(3):
        for sign in (-1,1):
            n=np.eye(3)[axis]*sign;u=np.eye(3)[(axis+1)%3];v=np.cross(n,u)
            for x,y in [(-1,-1),(1,-1),(1,1),(-1,-1),(1,1),(-1,1)]:
                pt=t[:3,:3]@(h*(n+x*u+y*v))+t[:3,3]
                norm=n@np.linalg.inv(t[:3,:3]);norm/=np.linalg.norm(norm)
                pts.append([*pt,*norm,0.,0.])
    records.append(dict(path=path,owner=k,material='RigAdapter',data=np.array(pts,'f'),tex=None,diffuse=list(m.GetDisplayColorAttr().Get()[0]),rough=.56,metal=0.))
    count+=1
assert count==13
tmp=f.with_suffix('.tmp')
with tmp.open('wb') as stream:pickle.dump(records,stream,protocol=5)
tmp.replace(f)
meta=D/'proof/source.json'
j=json.loads(meta.read_bytes());j.update(camera_primitives=count,visual_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
meta.write_text(json.dumps(j,indent=2)+'\n')
def edit(name,a,b):
    f=D/'sorbonne'/name;t=f.read_text()
    if b in t:return
    assert a in t
    f.write_text(t.replace(a,b))
edit('cycles.py','if r["material"].startswith("NVIDIA_")]','if r["material"].startswith("NVIDIA_") or r["material"]=="RigAdapter"]')
edit('cycles.py','assert len(arm) == 24','assert len(arm) == 37')
edit('cycles.py','r["owner"], r["material"], r["diffuse"],','r["owner"], r["material"]+("_spacer" if r["path"].endswith("wrist_adapter_26mm") else ""), r["diffuse"],')
edit('cycles_worker.py','if stem in arm:', 'if stem in arm or o.name.startswith("Flange spacer"):')
shutil.copyfile(Path(__file__),D/'code'/Path(__file__).name)
print('preserved',count,'camera parts')
