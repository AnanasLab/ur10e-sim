"""Audit the deployable native scenes, PBR bindings, physical signatures and motion controls."""
import json, hashlib, os, pickle
from pathlib import Path
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdPhysics
import mujoco as mj
D=Path.cwd()
pr=D/'proof'
M=json.loads((pr/'source.json').read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def check_usd(path,prefix,empty):
    stage=Usd.Stage.Open(str(path))
    total=0;slots=0; count=0;coll=0
    for p in stage.Traverse():
        coll+=int(p.HasAPI(UsdPhysics.CollisionAPI))
        if not str(p.GetPath()).startswith(prefix):continue
        if '/Render/' in str(p.GetPath()) and p.IsA(UsdGeom.Mesh) and str(p.GetPath()).split('/')[3] in M['links']:
            assert p.GetName()=='NVIDIA_UR10e' and not empty and not p.HasAPI(UsdPhysics.CollisionAPI)
            k=str(p.GetPath()).split('/')[3]
            mesh=UsdGeom.Mesh(p)
            t=len(mesh.GetFaceVertexCountsAttr().Get())
            assert t==M['links'][k]['triangles']
            total+=t;count+=1
            assert mesh.ComputeVisibility()=='inherited'
            used=np.zeros(t,dtype='i')
            for g in UsdShade.MaterialBindingAPI(p).GetMaterialBindSubsets():
                ix=np.array(g.GetIndicesAttr().Get())
                name=g.GetPrim().GetName()
                assert len(ix)==M['links'][k]['materials'][name]
                np.add.at(used,ix,1)
                mat=UsdShade.MaterialBindingAPI(g.GetPrim()).ComputeBoundMaterial()[0]
                assert mat.GetPrim().GetName()=='NVIDIA_'+name
                sh=mat.ComputeSurfaceSource('mdl')[0]
                assert sh.GetPrim().GetAttribute('info:mdl:sourceAsset').Get().path=='OmniPBR.mdl'
                spec=M['materials'][name]
                for src,dst in [('diffuse_color_constant','diffuse'),('metallic_constant','metal'),('reflection_roughness_constant','rough')]:
                    assert np.allclose(sh.GetInput(src).Get(),spec[dst],rtol=0,atol=1.e-7)
                slots+=1
            assert np.all(used==1)
    assert (count,slots,total)==((0,0,0)if empty else(7,24,1598400)),(path,count,slots,total)
    return dict(links=count,materials=slots,triangles=total,colliders=coll)
def check_mj(path,empty):
    m=mj.MjModel.from_xml_path(str(path))
    geom=[m.geom(i) for i in range(m.ngeom)if '__NVIDIA_' in m.geom(i).name]
    assert len(geom)==(0 if empty else 24)
    total=0
    for g in geom:
        assert not g.contype[0] and not g.conaffinity[0]
        mat=m.mat(int(g.matid[0]));key=mat.name.split('__NVIDIA_')[-1];rec=M['materials'][key]
        assert abs(float(m.mat_roughness[mat.id])-rec['rough'])<1e-5
        assert abs(float(m.mat_metallic[mat.id])-rec['metal'])<1e-5
        total+=int(m.mesh_facenum[g.dataid[0]])
    assert total==(0 if empty else 1598400)
    return dict(groups=len(geom),triangles=total,colliders=int((m.geom_contype!=0).sum()))
def check_traces():
    data={}
    for mode,ref in [('rtx','pxref'),('studio','mjref'),('mj','mjref')]:
        v=np.load(pr/'trace'/mode/'trace.npz');r=np.load(pr/'trace'/ref/'trace.npz')
        data[mode]={k:float(np.max(abs(v[k]-r[k]))) for k in r.files}
        assert v['cameras'].shape==(16,4,4,4) and len(v['objects'])==16
        assert np.max(abs(v['q'][15]-v['q'][0]))>.01
        assert max(data[mode].values())<1.e-6, data[mode]
    return data
assert sha('artifacts/visual.pkl')==M['visual_sha256'] and sha('source/Isaac/PhysicalChess.usdc')==M['usd_sha256']
assert sha('artifacts/robot.json')==M['original_physics']
for name,r in M['files'].items():assert sha(D/'vendor/ur10e'/name)==r['sha256']
for name,r in json.loads((D/'scenes/manifest.json').read_text()).items():assert sha(D/'scenes'/name)==r['sha256']
check=check_usd(D/'source/Isaac/PhysicalChess.usdc','/World/UR10e/',False)
stats={}
for name,number in [('chess',619),('chess_led',619),('drop',424),('stand',422),('empty',386)]:
    usd=check_usd(D/'scenes/isaac'/(name+'.usdc'),'/World/Robot/',name=='empty')
    xml=check_mj(D/'scenes/mujoco'/(name+'.xml'),name=='empty')
    assert usd['colliders']==xml['colliders']==number
    stats[name]=dict(mujoco=xml,isaac=usd)
    print(name,usd,xml,flush=True)
d=check_traces()
res=dict(motion=d,scenes=stats,render=check)
for label in ['old','new']:
    values=json.loads((pr/label/'performance.json').read_text());assert len(values)==45
    res[label]=dict(zip(('median','p95'),np.percentile(values,[50,95])))
(pr/'verified.json').write_text(json.dumps(res,indent=2)+'\n')
print(d,'VERIFIED')
