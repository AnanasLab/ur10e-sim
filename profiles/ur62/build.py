"""Adapt the visual layers of the NVIDIA Isaac Sim 6.2 UR10e to the measured Sorbonne FK."""
import hashlib, json, os, pickle, shutil, sys, time
from pathlib import Path
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdPhysics, Gf, Vt
from scipy.spatial.transform import Rotation
from sorbonne.model import fk, last, ARM, Q0, ROOT, ART, cameras
I=np.eye(4)
url='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Robots/UniversalRobots/ur10e/'
source=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
profile=ROOT/'results/parallel-20261212/full'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def symlink(src,dst):
    if dst.is_symlink():assert dst.resolve()==src.resolve(),dst
    elif not dst.exists():dst.symlink_to(src.resolve())
    else:raise FileExistsError(dst)
def setup():
    if out.exists() and not (out/'BUILDING').is_file():raise FileExistsError(out)
    out.mkdir(exist_ok=True)
    (out/'BUILDING').touch()
    for name in ['source/Isaac','artifacts','results','cache','logs','vendor/ur10e/configuration','proof','scenes','code']:
        (out/name).mkdir(exist_ok=True,parents=True)
    for name in ['sorbonne','tools','bin','tests','examples']:
        shutil.copytree(ROOT/name,out/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    # When rebuilding after activation, the root CLI dispatches to current.
    # A standalone profile must always enter its own Python package.
    original=ROOT/'bin/sorbonne-atlas'
    if not original.exists():original=ROOT/'bin/sorbonne'
    (out/'bin/sorbonne').write_text(original.read_text().replace(' -m sorbonne ',' -P -m sorbonne '))
    for name in ['configs','.venv','cache/gllib','cache/blender-4.5.3-linux-x64','results/references','results/cases','results/motion']:
        if (ROOT/name).exists():symlink(ROOT/name,out/name)
    for top,ignore,origin in [('source',('Isaac',),ROOT),('source/Isaac',('PhysicalChess.usdc',),ROOT),('artifacts',('visual.pkl','msh'),profile)]:
        for f in (origin/top).iterdir():
            if f.name not in ignore and f.name!='__pycache__':symlink(f,out/top/f.name)
    shutil.copyfile(profile/'wide.json',out/'wide.json')
    shutil.copytree(Path(__file__).parent,out/'code',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    files={}
    for rel in ['ur10e.usd']+['configuration/ur10e_'+n+'.usd' for n in ('base','physics','sensor','robot','Gripper_2F_85','Gripper_2F_140')]:
        path=out/'vendor/ur10e'/rel
        shutil.copyfile(source/rel,path)
        files[rel]=dict(bytes=path.stat().st_size,sha256=sha(path))
    return files

def xform(c,p):return np.array(c.GetLocalToWorldTransform(p)).T.copy()
def save(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def make():
    files=setup()
    src=Usd.Stage.Open(str(out/'vendor/ur10e/ur10e.usd'))
    root=src.GetDefaultPrim()
    assert root.GetVariantSet('Gripper').GetVariantSelection()=='None'
    assert UsdGeom.GetStageMetersPerUnit(src)==1 and UsdGeom.GetStageUpAxis(src)=='Z'
    # Joint axes in our calibrated model are Z Y Y Y Z Y. NVIDIA uses local Z for each joint.
    # Place the nominal Sorbonne link origins on the NVIDIA joint lines. The two
    # translations along the upper-arm and forearm axes are UR mounting offsets.
    a=ARM['bodies'][:7]; keys=[r['name'] for r in a]
    c=UsdGeom.XformCache()
    global_rot=np.diag([-1.,-1.,1.,1.])
    nv={k:global_rot@xform(c,root.GetChild(k)) for k in keys}
    old=last(fk(np.zeros(6),0))
    nom={}
    for i,k in enumerate(keys):
        T=I.copy(); T[:3,:3]=np.rint(old[k][:3,:3])
        T[:3,3]=nv[k][:3,3]
        if i==2:T[1,3]=-.176
        elif i in (3,4):T[1,3]=-.039
        elif i==5:T[2,3]=nv[keys[4]][2,3]
        elif i==6:T[1,3]=nv[keys[5]][1,3]
        nom[k]=T
    # Test the conversion independently by applying the two joint conventions.
    maps={k:np.linalg.inv(nom[k])@nv[k] for k in keys}
    byjoint={str(j.GetRelationship('physics:body1').GetTargets()[0]).split('/')[-1]:j for j in src.Traverse() if j.IsA(UsdPhysics.RevoluteJoint)}
    assert len(byjoint)==6
    deviations=[]
    for q in np.vstack((np.zeros(6),Q0,np.random.default_rng(42).uniform(-np.pi,np.pi,(100,6)))):
        B=nom[keys[0]];N=nv[keys[0]]
        for j,k in enumerate(keys[1:]):
            parent=keys[j]
            B=B@np.linalg.inv(nom[parent])@nom[k]
            B[:3,:3]=B[:3,:3]@Rotation.from_rotvec(q[j]*np.array(a[j+1]['axis'])).as_matrix()
            J=byjoint[k]
            axis=np.eye(3)['XYZ'.index(J.GetAttribute('physics:axis').Get())]
            rot=J.GetAttribute('physics:localRot1').Get()
            axis=np.array(rot.Transform(Gf.Vec3f(*axis)))
            N=N@np.linalg.inv(nv[parent])@nv[k]
            N[:3,:3]=N[:3,:3]@Rotation.from_rotvec(q[j]*axis).as_matrix()
            deviations.append(np.max(np.abs(B@maps[k]-N)))
    print('nominal pose deviation',max(deviations),flush=True)
    assert max(deviations)<5e-6
    dst=out/'source/Isaac/PhysicalChess.usdc'
    shutil.copyfile(ROOT/'source/Isaac/PhysicalChess.usdc',dst)
    stage=Usd.Stage.Open(str(dst))
    old_records=pickle.load((ART/'visual.pkl').open('rb'))
    unwanted=[r for r in old_records if r['owner'] in keys and '/Render/' in r['path']]
    removed={r['path'] for r in unwanted}
    records=[r for r in old_records if r['path'] not in removed]
    oldsum=sum(len(r['data'])//3 for r in unwanted)
    mats={};materials={}
    # The exporter's RobotLooks scope survives the portable scene export unchanged.
    for name in ('Black','Gray','Malibu','Mercury'):
        orig=root.GetChild('Looks').GetChild(name)
        p='/World/RobotLooks/NVIDIA_'+name
        assert Sdf.CopySpec(orig.GetPrimStack()[0].layer,orig.GetPrimStack()[0].path,stage.GetRootLayer(),Sdf.Path(p))
        mat=UsdShade.Material(stage.GetPrimAtPath(p))
        shader=UsdShade.Shader(stage.GetPrimAtPath(p+'/Shader'))
        assert shader.GetPrim().GetAttribute('info:mdl:sourceAsset').Get().path=='OmniPBR.mdl'
        assert mat.ComputeSurfaceSource('mdl')[0].GetPrim()==shader.GetPrim()
        def inp(n):return shader.GetInput(n).Get()
        d=dict(diffuse=list(inp('diffuse_color_constant')),rough=inp('reflection_roughness_constant'),metal=inp('metallic_constant'))
        # Also expose the source constants to USD viewers without MDL.
        preview=UsdShade.Shader.Define(stage,p+'/PreviewSurface')
        preview.CreateIdAttr('UsdPreviewSurface')
        preview.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*d['diffuse']))
        for key,v in [('roughness',d['rough']),('metallic',d['metal'])]:
            preview.CreateInput(key,Sdf.ValueTypeNames.Float).Set(v)
        mat.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(),'surface')
        mats[name]=d;materials[name]=mat
    print(mats,flush=True)
    links={};total=0
    for p in src.Traverse(Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or '/visuals/' not in str(p.GetPath()):continue
        k=str(p.GetPath()).split('/')[2];assert k not in links and k in keys
        m=UsdGeom.Mesh(p)
        assert m.GetNormalsInterpolation()=='faceVarying' and m.GetOrientationAttr().Get()=='rightHanded'
        assert set(m.GetFaceVertexCountsAttr().Get())=={3}
        T=np.linalg.inv(nom[k])@global_rot@xform(c,p)
        V=np.asarray(m.GetPointsAttr().Get())@T[:3,:3].T+T[:3,3]
        F=np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
        N=np.asarray(m.GetNormalsAttr().Get())@np.linalg.inv(T[:3,:3])
        assert len(N)==F.size
        lengths=np.linalg.norm(N,axis=1)
        if lengths.min()<1.e-7:
            tri=V[F];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            N[lengths<1.e-7]=np.repeat(n,3,axis=0)[lengths<1.e-7]
        N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1.e-20)
        assert np.isfinite(V).all() and np.isfinite(N).all()
        group='/World/UR10e/'+k+'/Render'
        assert stage.GetPrimAtPath(group) and stage.RemovePrim(group)
        UsdGeom.Xform.Define(stage,group)
        path=group+'/NVIDIA_UR10e'
        mesh=UsdGeom.Mesh.Define(stage,path)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V.astype('f')))
        mesh.CreateFaceVertexIndicesAttr(m.GetFaceVertexIndicesAttr().Get())
        mesh.CreateFaceVertexCountsAttr(m.GetFaceVertexCountsAttr().Get())
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(N.astype('f')))
        mesh.SetNormalsInterpolation('faceVarying')
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateExtentAttr([Gf.Vec3f(*V.min(0)),Gf.Vec3f(*V.max(0))])
        subsetapi=UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        marked=np.zeros(len(F),dtype='i');groups={}
        for ch in p.GetChildren():
            if not ch.IsA(UsdGeom.Subset):continue
            mp=ch.GetRelationship('material:binding').GetTargets()[0]
            key=mp.name
            ids=np.asarray(ch.GetAttribute('indices').Get())
            assert key not in groups and len(ids)>0 and ids.min()>=0 and ids.max()<len(F)
            np.add.at(marked,ids,1)
            subset=subsetapi.CreateMaterialBindSubset(key,Vt.IntArray.FromNumpy(ids))
            assert UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(materials[key])
            data=np.zeros((len(ids),3,8),'f')
            data[:,:,:3]=V[F[ids]];data[:,:,3:6]=N.reshape(-1,3,3)[ids]
            records.append(dict(path=path+'/'+key,owner=k,material='NVIDIA_'+key,tex=None,**mats[key],data=data.reshape(-1,8)))
            groups[key]=len(ids)
        assert np.all(marked==1),np.unique(marked,return_counts=True)
        subsetapi.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
        links[k]=dict(source=str(p.GetPath()),triangles=len(F),materials=groups,transform=T.tolist(),minimum=V.min(0).tolist(),maximum=V.max(0).tolist())
        total+=len(F);print(k,len(F),groups,flush=True)
    assert len(links)==7 and sum(len(x['materials'])for x in links.values())==24
    stage.GetRootLayer().Save()
    with (out/'artifacts/visual.pkl').open('wb') as f:pickle.dump(records,f,protocol=5)
    result=dict(source=url,files=files,links=links,materials=mats,triangles=total,old_triangles=oldsum,nominal_fk_poses=102,max_nominal_matrix_diff=float(max(deviations)),source_rig=str(profile),
                original_physics=sha(ART/'robot.json'),visual_sha256=sha(out/'artifacts/visual.pkl'),usd_sha256=sha(dst))
    save(out/'proof/source.json',result)
    print('Imported',total,'triangles in place of',oldsum)
if __name__=='__main__':make()
