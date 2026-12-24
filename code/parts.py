"""Visual components in link coordinates. Model units here are mm."""
import json,os,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from shapely.geometry import Polygon, Point, LineString, box
from shapely.affinity import rotate,translate
from scipy.spatial import cKDTree
import trimesh as tm

DIR=Path(__file__).parent
D=Path(os.environ['D'])
A=json.loads((DIR/'anchors.json').read_text())
C=json.loads((DIR/'cameras.json').read_text())
X,Y,Z=np.eye(3)
I=np.eye(3)
PBR={
  'Print':([.018,.019,.022],.57,.02), 'Rubber':([.006,.007,.009],.69,0.),
  'Anodized':([.026,.028,.032],.36,.62), 'Profile':([.59,.608,.62],.32,.68),
  'Satin':([.69,.693,.68],.32,.52), 'Steel':([.62,.602,.56],.235,.82),
  'Brass':([.78,.464,.133],.305,.74), 'Glass':([.005,.006,.009],.173,.12),
  'Channel':([.029,.03,.032],.395,.03),'Rim':([.085,.087,.093],.34,.42),'Optic':([.015,.035,.057],.155,.42),
  'Coating':([.072,.106,.133],.235,.32)}
pieces=defaultdict(list)
fit={}
def unit(x):
    x=np.array(x,float);return x/np.linalg.norm(x)
def frame(z,x=None):
    z=unit(z)
    if x is None:x=X if abs(z[0])<.9 else Y
    y=unit(np.cross(z,x))
    return np.column_stack((np.cross(y,z),y,z))
def add(mat,m,p=(0,0,0),U=I):
    if len(m.faces)==0:return
    assert np.isfinite(m.vertices).all() and abs(abs(np.linalg.det(U))-1)<1e-5
    T=np.eye(4);T[:3,:3]=U;T[:3,3]=p
    m.apply_transform(T)
    pieces[owner,part,mat].append(m)
def group(k,name):
    global owner,part
    owner=k;part=name
def rr(w,h,r,x=0,y=0):
    if r==0:return box(x-w/2,y-h/2,x+w/2,y+h/2)
    a=max(.00001,w/2-r);b=max(.00001,h/2-r)
    return box(x-a,y-b,x+a,y+b).buffer(r,quad_segs=7)
def disk(r,x=0,y=0,n=12):return Point(x,y).buffer(r,quad_segs=n)
def slab(mat,poly,p,th,U=I):
    if poly.geom_type=='MultiPolygon':
        for item in poly.geoms:slab(mat,item,p,th,U)
        return
    m=tm.creation.extrude_polygon(poly,th,engine='earcut')
    m.apply_translation([0,0,-th/2])
    add(mat,m,p,U)
def cyl(mat,p,n,r,h,s=40):
    add(mat,tm.creation.cylinder(r,h,sections=s),p,frame(n))
def bar(mat,a,b,w,h,r=1,x=None):
    a,b=map(np.asarray,(a,b))
    slab(mat,rr(w,h,r),(a+b)/2,np.linalg.norm(b-a),frame(b-a,x))
def rod(mat,a,b,r):
    a,b=map(np.asarray,(a,b))
    cyl(mat,(a+b)/2,b-a,r,np.linalg.norm(b-a))
def socket(p,n,r=4):
    p=np.asarray(p);n=unit(n)
    cyl('Steel',p+.21*n,n,r*1.25,.5,24)
    cyl('Steel',p+n*(.25+.34*r),n,r,.68*r,24)
    cyl('Rubber',p+(.29+.68*r)*n,n,r*.51,.12,6)
def rail(a,b):
    # Four tee slots on 20 mm aluminium extrusion.
    a,b=np.array(a),np.array(b)
    poly=rr(20,20,.89)-disk(2.15,n=6)
    slot=Polygon([(-2.87,11),(-2.87,8.35),(-5.65,8.35),(-5.65,7.3),(-2.92,4.38),(2.92,4.38),(5.65,7.3),(5.65,8.35),(2.87,8.35),(2.87,11)])
    for i in range(4):poly-=rotate(slot,90*i,origin=(0,0))
    slab('Profile',poly,(a+b)/2,np.linalg.norm(b-a),frame(b-a))
def lens(o,U,x,y,r):
    # Metal rim, coated lens and aperture behind the black cover.
    c=o+U@np.array([x,y,.262])
    n=U[:,2]
    for mat,h,radius in [('Rim',.02,1),('Rubber',.08,.84),('Coating',.15,.69),('Optic',.22,.48),('Glass',.29,.32)]:
        cyl(mat,c+h*n,n,r*radius,.082,28)
def readcase(model):
    m=tm.load(D/'vendor/realsense'/({'415':'d415_housing','405':'d405','455':'d455'}[model]+'.stl'))
    if model=='415':
        m.apply_scale(1000)
        # Keep the separate original bezel and rear shell. The opaque cover hides internal PCBs.
        m=tm.util.concatenate([v for v in m.split(only_watertight=False) if v.extents[0]>95])
        assert len(m.faces)>9000
    return m
def optics(model,o,U,m):
    add('Satin',m,o,U)
    if model=='405':w,h,r=39.63,39.63,4.4;apertures=[(-9,0,4.81),(9,0,4.81)]
    elif model=='415':w,h,r=91.75,15.77,7.88;apertures=[(-38,0,3.8),(-17,0,3.2),(17,0,3.45),(38,0,3.8)]
    else:w,h,r=115.16,20.18,10.09;apertures=[(-47.5,0,5.34),(-29.5,0,4.87),(-11.5,0,5),(10,0,5.5),(47.5,0,5.34)]
    slab('Glass',rr(w,h,r),o+.037*U[:,2],.42,U)
    for x,y,r in apertures:lens(o,U,x,y,r)
def mobile(old,links,rig):
    d415_pair(rig)
    for tag,k,model in [('C5','wrist','405')]:
        owner='wrist_3_link' if tag=='C5' else 'shoulder_link'
        group(owner,tag+'_RealSense_D'+model)
        code=k+'_D'+model
        q=next(r for r in old if r['path'].endswith('/'+code))['data'][:,:3].astype(float)*1000
        T=np.array(rig.get(k,C[tag])['T_parent_optical'])@np.array(C[tag]['T_optical_housing'])
        if tag=='C5':T=np.linalg.inv(links[owner])@links['tool0']@T
        U=T[:3,:3]@np.diag([-1,1,-1])
        m=readcase(model)
        v=m.vertices@U.T
        o=(q.min(0)+q.max(0)-v.min(0)-v.max(0))/2
        # The original collision hull is decimated. Fit translation without changing orientation.
        for _ in range(3):
            d,i=cKDTree(v+o).query(q)
            o=o+np.median(q-(v[i]+o),0)
        d=cKDTree(v+o).query(q)[0]
        fit[k]=dict(max_vertex_mm=float(d.max()),median_vertex_mm=float(np.median(d)),front=o.tolist(),axes=U.tolist())
        assert d.max()<.35,(tag,d.max())
        optics(model,o,U,m)
        group(owner,tag+'_Seat')
        slab('Print',rr(37.8,37.8,4),o-26.7*U[:,2],7.9,U)
        slab('Rim',rr(41.8,41.8,5.3),o-11.52*U[:,2],.4,U)
        bar('Rubber',[-37,138,93],[-24,138,93],9,10,2)

def shoulder():
    group('shoulder_link','Shoulder_Riser')
    plate=disk(72,n=48)
    for t in np.arange(6)*np.pi/3+.16:
        x,y=np.cos(t)*65,np.sin(t)*65
        plate-=disk(3.88,x,y,7)
        cyl('Rubber',[x,y,95],Z,3.8,2,24)
        socket([x,y,96],Z,2.4)
    slab('Print',plate,[0,0,99.32],12.75)
    cyl('Rubber',[0,0,93.1],Z,71.8,1,100)
    cyl('Print',[0,0,105.6],Z,59.7,1.3,96)
    # Profile pair with printed gussets on either side of the lower socket.
    U=np.column_stack([Y,Z,X])
    side=Polygon([(-62,105),(-62,151),(-49,151),(-5,111),(-5,105)]).buffer(1.7)
    for sign in (-1,1):
        slab('Print',side,[sign*13,0,0],5.8,U)
        socket([sign*17,-47,138],X*sign,3.9)
    slab('Print',rr(54,48,3),[0,-33,108],6)
    slab('Print',Polygon([(-63,107),(-62,149),(-48,145),(-15,107)]),[0,0,0],24,U)
    group('shoulder_link','Lower_profile')
    rail([0,-51,137],[0,-110,161])
    group('shoulder_link','Elbow')
    # Constant wall around the bend, including round returns and nut slots.
    inner=LineString([(-92,154),(-128,169),(-128,208)]).buffer(15.6,cap_style=2,join_style=1)
    cuts=rr(9,17,3.4,-128,194) | rotate(rr(17,9,3.4,-106,160),-22,origin=(-106,160))
    slab('Print',inner-cuts,[0,0,0],31.2,U)
    slab('Rubber',cuts,[0,0,0],24,U)
    for sign in [-1,1]:
        for y,z in [(-128,193),(-106,160)]:
            socket([15.65*sign,y,z],sign*X,4.0)
    socket([0,-143.7,193],-Y,3.9)
    socket([0,-99,141],unit([0,-.39,-.92]),3.55)
    group('shoulder_link','Vertical_profile')
    rail([0,-128,204],[0,-128,379])
    group('shoulder_link','Camera_fork')
    poly=rr(30,75,3,-128,406.5)-rr(8.7,18,2,-128,384)
    slab('Print',poly,[0,0,0],30,U)
    slab('Rubber',rr(8.7,18,2,-128,384),[0,0,0],25,U)
    for s in (-1,1):socket([s*15.1,-128,384],s*X,4)
    socket([0,-143.1,384],-Y,4)
    # The folded two-level camera saddle meets the sleeve at z = 435 mm.
    for z in [245,251,350,356]:
        slab('Rubber',rr(21.3,21.3,1.9)-rr(20.1,20.1,1.0),[0,-128,z],1.9)
def wrist():
    group('wrist_3_link','Flange')
    # Round 26 mm spacer between the wrist and the 2F base.
    cyl('Anodized',[0,128,0],Y,46.6,26,88)
    for h in [116.2,139.5]:cyl('Rubber',[0,h,0],Y,46.85,1.1,88)
    for a in np.arange(8)*np.pi/4:
        n=[np.cos(a),0,np.sin(a)]
        if n[2]>.5:continue
        p=46.5*np.asarray(n)+128*Y
        cyl('Rubber',p,n,2.72,.8,20)
        cyl('Rim',p,n,1.55,1,6)
    group('wrist_3_link','Wrist_plate')
    # Edge fillets, two through-slots, tab screws and a recessed cable seat.
    U=np.column_stack([X,Z,-Y])
    poly=Polygon([(-60,111),(-60,54),(-48,35),(-27,19),(27,19),(48,35),(60,54),(60,111)]).buffer(1.5)
    poly-=disk(45.75)
    for s in [-1,1]:
        x=s*40
        poly-=rr(10.3,21,2.2,x,70)
        slab('Rubber',rr(10.22,10,1.7,x,66),[0,125,0],3.2,U)
        socket([x,126.7,66],Y,3.55)
        socket([x,121.96,66],-Y,3.55)
    slab('Print',poly,[0,125.98,0],8,U)
    for x in [-12,6]:socket([x,121.91,95],-Y,2.6)
    for s in [-1,1]:
        bar('Print',[s*22,124,37],[s*22,124,55],15,17,1.4)
    slab('Rubber',rr(38,28,5),[-3,121.57,93],.85,U)

def side_remove(path):
    name=path.rsplit('/',1)[1]
    return name.startswith(('C1_fixed_near_','C2_fixed_far_')) and not any(i in name for i in ('_mast','_boom','_led_strip','_mount_top_plate'))
def side(old):
    for tag,prefix in [('C1','C1_fixed_near_'),('C2','C2_fixed_far_')]:
        mesh={r['path'].rsplit('/',1)[-1][len(prefix):]:r['data'][:,:3].astype(float)*1000 for r in old if prefix in r['path']}
        def pos(name):
            a=mesh[name];return (a.max(0)+a.min(0))/2
        # The two original mounting centres are exact stereo anchors on the scene side of the glass.
        x=unit(pos('stereo_rim_2')-pos('stereo_rim_1'))
        v=mesh['lens_face']
        normal=np.linalg.svd(v-v.mean(0),full_matrices=False)[-1][-1]
        if normal@(pos('stereo_glass_1')-pos('stereo_rim_1'))<0:normal=-normal
        U=frame(normal,x)
        o=pos('lens_face')
        fit[tag]=dict(front=o.tolist(),axes=U.tolist(),stereo_mm=float(np.linalg.norm(pos('stereo_rim_2')-pos('stereo_rim_1'))))
        group('',tag+'_RealSense_D455')
        optics('455',o,U,readcase('455'))
        back=o-26*normal
        for sign in (-1,1):
            socket(back+sign*40.5*x,-normal,1.96)
        group('',tag+'_Hinges')
        pan=pos('pan_head');hi=pos('upper_axis');lo=pos('tilt_head')
        a=unit(pos('upper_axis_cap__1_001')-pos('upper_axis_cap__1'))
        b=unit(lo-pos('platform_clamp'))
        cyl('Anodized',pan+3*Z,Z,27.8,14,52)
        cyl('Rubber',pan-4*Z,Z,26.8,3,52)
        cyl('Anodized',pan-9*Z,Z,22.9,10,52)
        bar('Anodized',pan-8*Z,hi+10*Z,34,32,5,Y)
        cyl('Anodized',hi,a,23.9,46,54)
        for t in [-1,1]:
            cyl('Rubber',hi+23.4*t*a,a,19.5,2.1)
            cyl('Brass',hi+24.65*t*a,a,14.4,1.6)
            cyl('Brass',hi+25.37*t*a,a,12.5,.65)
        # Chamfered arm with collars at both ends, black friction discs and two lever locks.
        axis=unit(lo-hi)
        bar('Anodized',hi+14*axis,lo,29,30,7,a)
        cyl('Anodized',hi+32*axis,axis,19,17)
        cyl('Rubber',hi+38*axis,axis,19.35,2.8)
        cyl('Anodized',lo,b,16,45)
        for t in [-1,1]:
            cyl('Rubber',lo+t*23.5*b,b,14.5,3.8)
            cyl('Anodized',lo+t*25.8*b,b,12.8,1.8)
        for p,n,h in [(hi,b,24),(lo,b,26)]:
            cyl('Brass',p+(h+3)*n,n,8,7)
            cyl('Brass',p+(h+10)*n,n,5.9,10)
            bar('Brass',p+(h+10)*n,p+(h+20)*n+17*Z,5.6,10,2.1)
        n=unit(pan-hi-.4*Z*np.linalg.norm(pan-hi))
        if abs(n@Z)>.85:n=-Y
        n=unit(n-Z*(n@Z))
        rod('Anodized',pan+21*n,pan+34*n,4)
        cyl('Rubber',pan+34*n,n,11.3,9)
        group('',tag+'_QuickRelease')
        # The camera hangs upside down. Place the shoe on the upper edge of the casing.
        up=U[:,1]*np.sign(U[2,1])
        shoe=o-13*normal+14.45*up
        for m,h,w,depth,t in [('Anodized',2,53,24,4.35),('Rubber',4.5,51,22,1.1),('Anodized',8,65,28,6.6)]:
            slab(m,rr(w,depth,3),shoe+h*up,t,frame(up,x))
        btm=shoe+10*up
        bar('Anodized',lo,btm,30,25,4,x)
        for t in [-1,1]:
            socket(shoe+11.5*up+t*23*x,up,2.35)
        rod('Brass',btm-26*x,btm-39*x,4.7)
        cyl('Brass',btm-35*x,x,7.3,5)
        cyl('Rubber',btm-42*x,x,8,10,24)
        for i in np.arange(12)*np.pi/6:
            cyl('Anodized',btm-42*x+7.86*(np.cos(i)*normal+np.sin(i)*up),x,.72,9,7)
def corners():
    Q=np.array(A['Q']);c=np.array(A['center']);H=A['H']
    group('','Corner_feet')
    for sx,sy in [(1,-1),(-1,-1),(-1,1),(1,1)]:
        T=Q@np.diag([sx,sy,1])
        p=c+T@np.r_[A['X']-H/np.sqrt(35),A['Y']-H/np.sqrt(35),0]
        # L-shaped outside footprint. No intrusion into the measured playing volume.
        base=rr(78,78,3,-7,-7)-box(-64,-64,2,2)
        holes=[(-33,20),(20,-33)]
        for x,y in holes:base-=disk(5.43,x,y,8)
        slab('Print',base,p+T[:,2]*8.1,16.2,T)
        for x,y in holes:
            foot=p+T@np.r_[x,y,0.]
            cyl('Rubber',foot+T[:,2]*6,T[:,2],5.4,12)
            socket(foot+T[:,2]*12,T[:,2],3.7)
        # Central reinforcement on the diagonal, tapered to the wall's inclination.
        e=T@unit([1,1,0]);u=T[:,2];v=np.cross(e,u)
        poly=Polygon([(2,14),(41,14),(52,175),(52,204),(48,204)]).buffer(1.45)
        slab('Print',poly,p,5,np.column_stack([e,u,v]))
        # Black low lip along both edges.
        for a,b in [((-41,10,16),(-4,10,16)),((10,-41,16),(10,-4,16))]:
            bar('Print',p+T@a,p+T@b,2.8,2.9,.65)
    group('','Corner_fasteners')
    for p,n in A['screws']:
        p=np.array(p)*1000;n=unit(n)
        depth=11.5 if abs(n@Q[:,1])>.8 else 7
        q=p-n*(depth+7.96)
        cyl('Steel',q-n*.46,n,5.65,1,32)
        cyl('Steel',q-n*2.15,n,4.75,3.3,6)
        cyl('Rim',q-n*3.85,n,2.55,.18,22)
        cyl('Steel',q-n*4.11,n,2.28,.72,20)
        # Flush inner countersunk central fastener, on top of the original washer.
        cyl('Steel',p+.53*n,n,4.31,.62,32)
        cyl('Rim',p+.89*n,n,1.73,.14,6)
def gripper():
    # Place cap screws in link space, on the pivot axes of the gripper meshes.
    for prefix in ('left','right'):
        for link,x,y,z,r in [('inner_knuckle',19.42,0,0,2.4),('outer_finger',13.5,0,0,2.65),
                      ('outer_finger',13.5,82.46,-28.32,2.65),('outer_knuckle',11.9,21.83,13.68,2.34)]:
            group(prefix+'_'+link,'Robotiq_pivots')
            for sign in (-1,1):
                loc=np.array([sign*x-.18,y,z]);n=sign*X
                cyl('Rubber',loc-.35*n,n,r*1.41,.7,24)
                cyl('Steel',loc+.1*n,n,r*1.18,.35,24)
                cyl('Steel',loc+.43*n,n,r,.46,24)
                cyl('Rim',loc+.71*n,n,.46*r,.14,6)

def d415_pair(rig):
    # C3 = calibrated stream, now the lower D415. C4 = horizontal unit.
    # X of the CAD housing runs opposite to the RGB camera's right axis.
    T=np.array(rig['shoulder_down']['T_parent_optical'])
    lower=T[:3,:3]@np.diag([-1.,-1.,1.])
    level=frame(lower[:,2]*[1,1,0],lower[:,0])
    axis=level[:,2]
    optical=T[:3,3]*1000.
    # The measured extrinsic is the reference. Place the RGB aperture at x=38 mm.
    front=optical-38*lower[:,0]+8.0*lower[:,2]
    p=front-10.025*lower[:,2]
    center_hi=p+32*Z+1.5*axis
    front_hi=center_hi+10.025*axis
    mount={}
    for tag,k,U,o in [('C3','shoulder_down',lower,front),('C4','shoulder_up',level,front_hi)]:
        group('shoulder_link',tag+'_RealSense_D415')
        face=U[:,2]
        optics('415',o,U,readcase('415'))
        rgb=o+38*U[:,0]-8*face
        fit[k]=dict(front=o.tolist(),axes=U.tolist(),center_mm=(o-10.025*face).tolist(),
                    optical_mm=rgb.tolist(),angle_below_horizontal_deg=float(np.degrees(np.arcsin(-face[2]))),
                    mount='lower' if tag=='C3' else 'upper',calibrated=tag=='C3')
        group('shoulder_link',tag+'_Seat')
        back=o-20.05*face
        mount[tag]=back-4.9*face
        # The frame spans the rear of the two cases, leaving the vents clear.
        slab('Print',rr(95,21.5,4.0),back-2.65*face,5.75,U)
        for side in (-1,1):
            socket(back-5.62*face+side*35*U[:,0],-face,2.25)
            end=back+side*46.1*U[:,0]
            slab('Print',rr(10.2,21.2,3.8),end+face*0.1,4.6,frame(side*U[:,0],face))
            for h in (-6.7,6.7):
                socket(end+side*2.35*U[:,0]+h*U[:,1]-.7*face,side*U[:,0],1.9)
    group('shoulder_link','Camera_fork')
    # A single bent load path from the square mast to the two back plates.
    foot=np.array([0.,-128.,434.])
    a,b=mount['C3'],mount['C4']
    spine=foot+axis*16+Z*6
    knee=a-6*axis-3*Z
    cap=b-4*axis
    bar('Print',foot-5*axis,spine,30,17,2.4,level[:,0])
    bar('Print',spine-axis*4-4*Z,knee+axis*4+4*Z,27,13,2.0,level[:,0])
    bar('Print',knee-4*Z,cap+3*Z,36,9,1.8,level[:,0])
    for back,tip in [(knee,a),(cap,b)]:
        bar('Print',back-2*axis,tip+axis,35,10,1.2,level[:,0])
    for n,start,end in [('upper_plate_1',knee-6*Z,cap+6*Z),('upper_plate_2',foot, knee)]:
        U=frame(end-start,level[:,0])
        fit[n]=dict(center_mm=((start+end)/2).tolist(),axes=U.tolist(),size_mm=[36 if n.endswith('1')else 30,16,np.linalg.norm(end-start)+9])
def physics():
    # Keep the actual link, original hull vertices and mass. Move each convex
    # shape with its CAD model, and relocate its existing 75 g payload.
    from scipy.spatial.transform import Rotation
    original=json.loads((DIR/'previous.json').read_text())['fit']
    path=D/'artifacts/robot.json'
    assert path.is_file() and not path.is_symlink()
    arm=json.loads((Path(os.environ['P'])/'artifacts/robot.json').read_text())
    shapes={r['name']:r for r in arm['attachments']}
    inertia=next(b['inertia']for b in arm['bodies'] if b['name']=='shoulder_link')
    def shift(v):return (v@v)*I-np.outer(v,v)
    mass=inertia['mass']
    com=np.array(inertia['com'])
    origin=np.array(inertia['tensor'])+mass*shift(com)
    first=mass*com
    for key in ['shoulder_down','shoulder_up']:
        new,old=fit[key],original[key]
        Q=np.array(new['axes'])@np.array(old['axes']).T
        g=shapes[key+'_D415']
        assert np.allclose(g['q'],[0,0,0,1])
        p=np.array(g['p'])
        newp=(np.array(new['front'])+Q@(1000*p-old['front']))/1000
        g.update(p=newp.tolist(),q=Rotation.from_matrix(Q).as_quat().tolist(),
                 source='D415 housing / '+new['mount']+' / '+('calibrated table RGB' if key=='shoulder_down' else 'horizontal as observed'))
        m=.075
        size=np.ptp(g['vertices'],axis=0)
        tensor=m/12*np.diag(size@size-size**2)
        origin+=Q@tensor@Q.T-tensor+m*(shift(newp)-shift(p))
        first+=m*(newp-p)
    for name in ['upper_plate_1','upper_plate_2']:
        rec=fit[name]
        shapes['shoulder_camera_'+name].update(
            p=(np.array(rec['center_mm'])/1000).tolist(),q=Rotation.from_matrix(rec['axes']).as_quat().tolist(),
            size=(np.array(rec['size_mm'])/1000).tolist(),source='D415 folded bracket support envelope')
    com=first/mass
    out=origin-mass*shift(com)
    assert np.linalg.eigvalsh(out).min()>0
    inertia.update(com=com.tolist(),tensor=out.tolist())
    path.write_text(json.dumps(arm,ensure_ascii=False,indent=2)+'\n')

