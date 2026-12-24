"""Link-local D415 alignment audit using exported USD and MuJoCo geometries."""
from sorbonne.model import *
from pxr import Usd,UsdGeom
from scipy.spatial import cKDTree
import pickle, mujoco as mj
def audit():
    f=read(ROOT/'proof/geometry.json')['fit']
    r=np.array(RIG['shoulder_down']['T_parent_optical'])
    stage=Usd.Stage.Open(str(ROOT/'scenes/isaac/chess.usdc'))
    m=mj.MjModel.from_xml_path(str(ROOT/'scenes/mujoco/chess.xml'))
    data=mj.MjData(m);mj.mj_forward(m,data)
    def xform(node):return np.array(UsdGeom.Xformable(node).ComputeLocalToWorldTransform(0)).T.copy()
    base='/World/Robot/shoulder_link'
    tolink=np.linalg.inv(xform(stage.GetPrimAtPath(base)))
    prefix=base+'/Visual/Rig1290/'
    meshes=pickle.load((ART/'visual.pkl').open('rb'))
    result={}; extents=[]
    for k,tag in [('shoulder_down','C3'),('shoulder_up','C4')]:
        axes=tolink@xform(stage.GetPrimAtPath(prefix+k+'_optical'))
        U=axes[:3,:3]
        n=U[:,2]
        if tag=='C3':assert np.max(abs(axes-r))<1e-8
        else:assert abs(n[2])<1e-8
        front=stage.GetPrimAtPath(prefix+tag+'_RealSense_D415_Glass')
        v=np.asarray(UsdGeom.Mesh(front).GetPointsAttr().Get()).astype(float)*1000
        # The black cover is the broadest glass element. Check its actual front plane with PCA.
        nz=np.linalg.svd(v-v.mean(0),full_matrices=False)[-1][-1]
        glass_error=np.degrees(np.arccos(np.clip(abs(nz@n),0.,1.)))
        assert glass_error<.1,glass_error
        body=stage.GetPrimAtPath(prefix+tag+'_RealSense_D415_Satin')
        q=np.array(UsdGeom.Mesh(body).GetPointsAttr().Get())*1000
        extents.append([float(q[:,2].min()),float(q[:,2].max())])
        z=stage.GetPrimAtPath(base+'/'+k+'_D415')
        T=tolink@xform(z)
        hull=np.asarray(UsdGeom.Mesh(z).GetPointsAttr().Get())@T[:3,:3].T+T[:3,3]
        g=m.geom('arm_'+k+'_D415')
        lo=int(m.mesh_vertadr[g.dataid[0]]);sz=int(m.mesh_vertnum[g.dataid[0]])
        bid=g.bodyid[0]
        u=(m.mesh_vert[lo:lo+sz]@data.geom_xmat[g.id].reshape(3,3).T+data.geom_xpos[g.id]-data.xpos[bid])@data.xmat[bid].reshape(3,3)
        delta=float(cKDTree(hull).query(u)[0].max()*1e3)
        assert delta<.01,delta
        hull_err=float(cKDTree(q).query(1000*hull)[0].max())
        assert hull_err<1.,hull_err
        # No camera bracket inside the observing frustum beyond the clipping plane.
        near=RIG['shoulder_down']['near']
        K=np.array(RIG['shoulder_down']['K']);w,h=RIG['shoulder_down']['size']
        for rec in meshes:
            if rec['owner']!='shoulder_link' or '/Rig1290/' not in rec['path']:continue
            local=(rec['data'][:,:3].astype(float)-axes[:3,3])@U
            proj=local@K.T
            seen=(proj[:,2]>=near)&(proj[:,0]>=0)&(proj[:,1]>=0)&(proj[:,0]<proj[:,2]*w)&(proj[:,1]<proj[:,2]*h)
            assert not seen.any(),(rec['path'],k)
        result[k]=dict(down_deg=float(np.degrees(np.arcsin(-n[2]))),glass_axis_error_deg=float(glass_error),
                       collision_delta_mj_usd_mm=delta,max_hull_to_shell_mm=hull_err,center_mm=f[k]['center_mm'])
    assert extents[1][0]>extents[0][1]
    result['body_gap_z_mm']=extents[1][0]-extents[0][1]
    L=last(fk(Q0,0));T=cameras(L)['shoulder_down']
    c=np.array(TABLE['center']);Q=np.array(TABLE['Q'])
    t=np.dot(c-T[:3,3],Q[:,2])/np.dot(T[:3,2],Q[:,2])
    xy=Q.T@(T[:3,3]+t*T[:3,2]-c)
    result['ray_at_table_mm']=(xy*1000).tolist()
    # The measured axis can continue to the far panel. Check where the board
    # actually projects in the unwarped image, without aiming the sensor at it.
    assert t>0 and T[2,2]<0
    board=objects(Config(chess=True),{})['board']['pose']
    point=K@((board[:3,3]-T[:3,3])@T[:3,:3])
    uv=point[:2]/point[2]
    assert point[2]>0 and 0<uv[0]<w and 0<uv[1]<h
    result['board_center_px']=uv.tolist()
    print(result,flush=True)
    (ROOT/'proof/axes.json').write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':audit()
