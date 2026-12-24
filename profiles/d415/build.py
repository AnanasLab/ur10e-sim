"""Visual-only addition to the portable USD and the RGB mesh cache."""
from parts import *
from sorbonne.model import fk,last,Q0,RIG,ROOT
from pxr import Sdf, Usd, UsdGeom, UsdShade, Gf, Vt
import pickle,shutil
src=Path(os.environ['P'])
assert D.resolve()==ROOT.resolve() and not (D/'RELEASED').exists()
file='source/Isaac/PhysicalChess.usdc'
old=pickle.load((src/'artifacts/visual.pkl').open('rb'))
def remove(r):
    return r['material']=='RigAdapter' or r['path'].split('/')[-1] in ('shoulder_up_D415','shoulder_down_D415','shoulder_camera_mount_plate','C5_wrist_camera_plate','wrist_D405') or side_remove(r['path'])
mobile(old,last(fk(Q0,0)),RIG)
shoulder()
physics()
wrist()
gripper()
side(old)
corners()
shutil.copyfile(src/file,D/file)
s=Usd.Stage.Open(str(D/file))
layer=s.GetRootLayer()
records=[];removed=[]
for r in old:
    if remove(r):
        assert s.RemovePrim(r['path']),r['path']
        removed.append(r['path'])
    else:records.append(r)
materials={}
def bind(mat,mobile):
    key=('mobile' if mobile else 'static',mat)
    if key in materials:return materials[key]
    p=('/World/RobotLooks/'if mobile else '/World/PhysicalStand/RigLooks/')+'Rig1290_'+mat
    if not mobile:UsdGeom.Scope.Define(s,'/World/PhysicalStand/RigLooks')
    assert Sdf.CopySpec(layer,Sdf.Path('/World/RobotLooks/NVIDIA_Gray'),layer,Sdf.Path(p))
    m=UsdShade.Material(s.GetPrimAtPath(p))
    sh=UsdShade.Shader(s.GetPrimAtPath(p+'/Shader'));pre=UsdShade.Shader(s.GetPrimAtPath(p+'/PreviewSurface'))
    assert m.ComputeSurfaceSource('mdl')[0].GetPrim()==sh.GetPrim()
    color,rough,metal=PBR[mat]
    for k,j,v in [('diffuse_color_constant','diffuseColor',Gf.Vec3f(*color)),('reflection_roughness_constant','roughness',rough),('metallic_constant','metallic',metal)]:
        assert sh.GetInput(k).Set(v) and pre.GetInput(j).Set(v)
    materials[key]=m
    return m
report={}
# Keep every vertex of the rounded contact surface. Change only the printed finish.
for r in records:
    if '/Rounded_corner_' not in r['path']: continue
    mesh=s.GetPrimAtPath(r['path'])
    assert UsdShade.MaterialBindingAPI.Apply(mesh).Bind(bind('Channel',False))
    color,rough,metal=PBR['Channel']
    r.update(material='Rig1290_Channel',diffuse=color,rough=rough,metal=metal)
    report[r['path']]=len(r['data'])//3
for (k,label,mat),meshes in pieces.items():
    group=('/World/UR10e/'+k if k else '/World/PhysicalStand')+'/Rig1290'
    UsdGeom.Xform.Define(s,group)
    path=group+'/'+label+'_'+mat
    model=tm.util.concatenate(meshes)
    model.update_faces(model.nondegenerate_faces(height=1e-5))
    model.remove_unreferenced_vertices()
    model=tm.graph.smooth_shade(model,angle=np.radians(35))
    V=model.vertices.astype('f')*.001
    F=model.faces.astype('i')
    N=model.vertex_normals[F].reshape(-1,3).astype('f')
    bad=np.linalg.norm(N,axis=1)<.9
    if bad.any():N[bad]=np.repeat(model.face_normals,3,axis=0)[bad]
    assert np.isfinite(N).all() and np.min(np.linalg.norm(N,axis=1))>.96,(path,bad.sum())
    mesh=UsdGeom.Mesh.Define(s,path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.ravel()))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F),3,'i')))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(N))
    mesh.SetNormalsInterpolation('faceVarying')
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateExtentAttr([Gf.Vec3f(*V.min(0).tolist()),Gf.Vec3f(*V.max(0).tolist())])
    assert UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(bind(mat,bool(k)))
    color,rough,metal=PBR[mat]
    data=np.zeros((F.size,8),'f')
    data[:,:3]=V[F.ravel()];data[:,3:6]=N
    records.append(dict(path=path,owner=k,material='Rig1290_'+mat,tex=None,diffuse=color,rough=rough,metal=metal,data=data))
    report[path]=len(F)
assert len([p for p in removed if '/UR10e/' in p])==18
for name in ['shoulder_down','shoulder_up']:
    f=fit[name]
    T=np.eye(4);T[:3,:3]=np.array(f['axes'])@np.diag([-1.,-1.,1.]);T[:3,3]=np.array(f['optical_mm'])/1000
    x=UsdGeom.Xform.Define(s,'/World/UR10e/shoulder_link/Rig1290/'+name+'_optical')
    x.AddTransformOp().Set(Gf.Matrix4d(T.T.tolist()))
layer.Save()
with (D/'artifacts/visual.pkl').open('wb') as f:pickle.dump(records,f,protocol=5)
(D/'proof/geometry.json').write_text(json.dumps(dict(fit=fit,removed=removed,materials=PBR,triangles=report),indent=2))
print('BUILT',len(removed),len(report),sum(report.values()),flush=True)
