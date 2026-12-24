"""Rebuild the registered room, with independently removable photo-textured equipment."""
import room_clear as room
from room_clear import *
import hashlib,shutil
root=Path(os.environ['T']); A=root; room.A=root
audit={'frame':'UR Base','unit':'m','sources':{},'fit':{}}
cv.setNumThreads(3)
def estimate(name,points,axis,prior,window):
    v=np.concatenate([locate(i,p)[:,axis] for i,p in points])
    ok=v[np.isfinite(v)&(abs(v-prior)<window)]
    assert len(ok)>3,(name,v)
    med=float(np.median(ok))
    audit['fit'][name]={'scan':[i for i,p in points],'inliers':len(ok),'median_m':med,'mad_m':float(np.median(abs(med-ok)))}
    return med
def sample(x,y,w,h):
    return np.mgrid[x:x+w:10,y:y+h:10].reshape(2,-1).T
def patch3(name,i,polygon,zrange,step=5,brightness=.76):
    # Triangulate valid depth samples in the clipped source. No triangle across a missing pixel.
    poly=np.int32(polygon);x,y,w,h=cv.boundingRect(poly)
    mask=np.zeros((600,800),'u1');cv.fillPoly(mask,[poly],255)
    submask=mask[y:y+h,x:x+w]
    roi=cv.resize(scan(i),(1600,1200),interpolation=cv.INTER_AREA)[2*y:2*(y+h),2*x:2*(x+w)].copy()
    a=cv.resize(submask,(2*w,2*h),interpolation=cv.INTER_LINEAR);roi[a==0]=0
    add(name,np.dstack((roi,a)),[i])
    yy,xx=np.mgrid[y:y+h:step,x:x+w:step]
    coords=np.stack([xx.ravel(),yy.ravel()],axis=-1)
    raw=depth(i).astype('f')
    dz=cv.remap(cv.medianBlur(raw,3),np.float32((coords.reshape(*xx.shape,2)+.5)*.32-.5),None,cv.INTER_LINEAR).ravel()
    xyz=T[i-1,:3,3]+rays(i,(coords+.5)*2.4-.5)*dz[:,None]
    xyz[:,2]=np.clip(xyz[:,2],*zrange)
    verts=np.c_[xyz,(coords-[x,y]+.5)/[w,h],np.ones(len(xx.ravel())),np.full(len(dz),brightness)]
    ix=np.arange(len(dz)).reshape(xx.shape)[:-1,:-1].ravel()
    m=xx.shape[1]; faces=(ix[:,None]+np.array([0,1,m+1,0,m+1,m])).reshape(-1,3)
    ok=(dz>0)&np.isfinite(xyz).all(1)&(cv.dilate(mask,np.ones((9,9),'u1'))[coords[:,1],coords[:,0]]>0)
    faces=faces[ok[faces].all(1)&(np.ptp(dz[faces],axis=1)<.065)]
    assert len(faces)>12
    parts[name].append(verts[faces.ravel()])
def panels():
    xm=estimate('west_panel',[(397,sample(126,91,157,92)),(370,sample(468,63,131,82))],0,-.83,.045)
    xp=estimate('east_panel',[(198,sample(361,95,84,135)),(200,sample(411,105,70,121)),(431,sample(45,99,150,65))],0,.82,.045)
    add('inside_west',crop(397,[46,82,296,54,324,235,109,265],520,361),[397])
    add('inside_east',crop(198,[361,78,447,76,441,241,361,240],245,370),[198])
    add('panel_outer',crop(205,[394,283,693,169,699,307,395,434],474,204),[205])
    add('panel_lip',crop(397,[70,60,296,39,297,53,70,74],422,25),[397])
    for x,sign,name in [(xm,-1,'inside_west'),(xp,1,'inside_east')]:
        u=x+.025*sign;lo=-1.173;hi=.53;zt=-.105;zb=-.859
        quad(name,xface(x,lo,hi,zt,zb),[.80,.81,.58,.55])
        quad('panel_outer',xface(u,lo,hi,zt,zb),.72)
        for side in [hi,lo]:quad('panel_lip',yface(side,x,u,zt,zb),.72)
        quad('panel_lip',flat(zt,x,u,lo,hi),.9)
        quad('panel_lip',flat(zb,x,u,lo,hi),.55)
        quad('panel_lip',xface(x-.001*sign,lo,hi,zt,zt-.022),.7)
        quad('panel_lip',xface(x-.001*sign,lo,hi,zb+.025,zb),.47)
        quad('panel_lip',xface(x-.002*sign,hi-.023,hi,zt,zb),.66)
def cabinet():
    z=estimate('cabinet_top',[(198,sample(268,237,45,95)),(370,sample(512,389,57,79)),(397,sample(319,314,78,102))],2,-.347,.045)
    ends=np.stack([at(198,[[256,228],[343,227],[342,354],[224,355]],2,z),
                   at(370,[[570,538],[443,465],[547,283],[661,333]],2,z),
                   at(173,[[75,135],[175,135],[106,271],[-12,271]],2,z)])
    x0=np.median(ends[:,2:,0]);x1=np.median(ends[:,:2,0]);y0=np.median(ends[:,1:3,1]);y1=np.median(ends[:,[0,3],1])
    zb=estimate('cabinet_bottom',[(198,sample(267,427,70,13)),(200,sample(311,425,66,21))],2,-.627,.095)
    audit['cabinet_bounds']=[[x0,y0,zb],[x1,y1,z]]
    add('cabinet_front',crop(198,[226,355,343,354,343,438,250,441],306,251),[198])
    add('cabinet_back',crop(397,[319,510,461,498,445,554,342,570],275,226),[397])
    add('cabinet_side',crop(173,[121,272,175,155,201,234,159,348],377,208),[173])
    add('cabinet_top',crop(397,[319,291,434,281,462,495,316,507],330,575),[397])
    quad('cabinet_top',[[x0,y0,z],[x0,y1,z],[x1,y1,z],[x1,y0,z]],.53)
    quad('cabinet_front',xface(x0,y1,y0,z,zb),[.51,.55,.42,.4])
    quad('cabinet_back',xface(x1,y0,y1,z,zb),.51)
    for y in (y0,y1):quad('cabinet_side',yface(y,x0,x1,z,zb),[.63,.69,.52,.45])
    quad('cabinet_side',flat(zb,x0,x1,y0,y1),.29)
    # Approximate the extrusion sections seen in scans 173/198, below the cabinet.
    add('extrusion',crop(173,[346,256,436,256,436,280,346,280],246,52),[173])
    def beam(xa,xb,ya,yb,za,zb):
        for x in (xa,xb):quad('extrusion',xface(x,ya,yb,zb,za),.39)
        for y in (ya,yb):quad('extrusion',yface(y,xa,xb,zb,za),.42)
        quad('extrusion',flat(zb,xa,xb,ya,yb),.54)
        quad('extrusion',flat(za,xa,xb,ya,yb),.32)
    for x in [x0+.023,x1-.023]:
        beam(x-.022,x+.022,-.33,y1+.02,-.841,-.777)
        for y in [y0+.03,y1-.03]:
            beam(x-.02,x+.02,y-.025,y+.025,-.777,zb-.039)
        beam(x-.022,x+.022,y0,y1,zb-.039,zb)
    for y in [.285,y1]:
        beam(-.81,.80,y-.02,y+.02,-.84,-.779)
    audit['approximate']=['extrusion sections and support spacing','thin wires','carpet shading']
    # Surface detail from measured depth over the floor and the cropped black and red coils.
    patch3('coil_red',172,[(80,542),(149,486),(165,439),(205,404),(272,390),(300,444),(269,526),(211,540)],(-.858,-.763),3,.74)
    patch3('coil_rear',353,[(340,554),(337,512),(357,478),(427,472),(438,554),(422,579)],(-.857,-.751),3,.72)
    patch3('coil_side',349,[(510,460),(525,432),(580,432),(621,469),(653,517),(645,556),(574,563),(537,542)],(-.855,-.768),3,.71)
    add('red_wire',crop(172,[186,416,189,416,191,431,188,431],9,24),[172])
    add('black_wire',crop(349,[408,434,418,434,417,446,402,448],26,21),[349])
    for i,pts in enumerate([[[-.212,.55,-.559],[-.275,.52,-.72],[-.383,.46,-.781],[-.488,.46,-.80],[-.662,.46,-.839],[-.783,.386,-.843]],
                           [[-.218,.61,zb],[-.313,.61,-.763],[-.401,.49,-.806],[-.372,.294,-.831]],
                           [[-.031,.36,-.821],[-.16,.378,-.781],[-.211,.305,-.656],[-.196,.224,-.493],[-.179,.175,-.244],[-.118,.16,-.089]]]):
        from scipy.interpolate import CubicSpline
        a=CubicSpline(np.arange(len(pts)),pts)(np.linspace(0,len(pts)-1,45))
        for p,q in zip(a,a[1:]):line(p,q,.005 if i==0 else .006,'red_wire' if i==0 else 'black_wire',.83)
def main():
    before=np.load(Path(os.environ['B'])/'data/direct.npz')
    panels();cabinet()
    near=assemble()
    data={n:before[n] for n in before.files}
    # Ambient occlusion on carpet under the aluminium frame. Kept in world coordinates.
    carpet=data['carpet360'];hh,ww=carpet.shape[:2]
    j,i=np.ogrid[:hh,:ww];y=ymin-.02+(ymax-ymin+.04)*(j-10)/(hh-20);x=xmin-.02+(xmax-xmin+.04)*(i-10)/(ww-20)
    shade=1-.69*np.exp(-((x/.83)**6+((y-.185)/.549)**6))
    data['carpet360']=clip(carpet*shade[:,:,None])
    data.update(near)
    for n in near:
        if n.startswith('mesh_'):assert np.isfinite(near[n]).all()
    np.savez(root/'data/direct_tmp.npz',**data)
    (root/'data/direct_tmp.npz').replace(root/'data/direct.npz')
    shutil.copyfile(Path(os.environ['B'])/'data/tone.json',root/'data/tone.json')
    audit.update(sources=log,near=[n for n in near if not n.startswith('mesh_')],room_source='room-next/clear',sha256=hashlib.sha256((root/'data/direct.npz').read_bytes()).hexdigest())
    # Distant lower classroom furniture, outside the two occupied near desks and sign.
    from plyfile import PlyData
    from scipy.spatial.transform import Rotation
    path=Path(os.environ['G']).parent/'splat_urbase/point_cloud.ply'
    p=PlyData.read(str(path))['vertex'].data
    x,y,z=[p[n] for n in 'xyz']
    keep=(x>-3.72)&(x<.90)&(y<-3.83)&(y>-8.4)&(z>-.84)&(z<.075)
    p=p[keep]
    def series(key,n):return np.stack([p[key+'_'+str(i)] for i in range(n)],1)
    quat=series('rot',4)
    r=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix()
    scale=np.exp(series('scale',3))
    a=r*scale[:,None,:]
    cov=(a@a.transpose(0,2,1))[:,*np.triu_indices(3)]
    sh=series('f_rest',45).reshape(-1,3,15).transpose(0,2,1).reshape(-1,45)
    alpha=1/(1+np.exp(-np.clip(p['opacity'],-60,60)))
    g=np.column_stack([p['x'],p['y'],p['z'],cov,alpha,series('f_dc',3),sh]).astype('f')
    far=np.ascontiguousarray(g[(alpha>.12)&(scale.max(1)<.06)])
    audit.update(far_count=len(far),far_source=str(path),far_extent=[[-3.72,-8.4,-.84],[.9,-3.83,.075]])
    assert far.shape[1]==58 and np.isfinite(far).all()
    assert len(far)>200
    np.save(root/'data/far.npy',far)
    (root/'data/manifest.json').write_text(json.dumps(audit,indent=2))
    print('world',audit['fit'],audit['cabinet_bounds'],len(far),flush=True)
if __name__=='__main__':main()


