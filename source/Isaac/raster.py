"""OpenGL raster observation of the composed Isaac USD, including anisotropic SH3 splats."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'gllib'))
import moderngl as gl
import numpy as np
from pxr import Usd, UsdGeom, UsdShade
from PIL import Image
from response import region_for

MESH_VERT = """#version 430
uniform mat4 mvp, model;
in vec3 pos,normal; in vec2 uv;
out vec3 n; out vec2 texcoord;
void main(){gl_Position=mvp*vec4(pos,1);n=transpose(inverse(mat3(model)))*normal;texcoord=uv;}
"""
MESH_FRAG = """#version 430
in vec3 n; in vec2 texcoord;
uniform vec3 diffuse; uniform sampler2D tex; uniform bool textured; uniform uint region; uniform float alpha,unlit;
layout(location=0) out vec4 color; layout(location=1) out uint label;
void main(){vec3 base=textured?pow(texture(tex,texcoord).rgb,vec3(2.2)):diffuse;
 float light=0.46+0.74*max(0.,dot(normalize(n),normalize(vec3(-.26,-.64,.72))));
 float opacity=alpha*(textured?texture(tex,texcoord).a:1.);
 if(opacity<0.05)discard;
 color=vec4(pow(clamp(base*mix(light,1.,unlit),0.,1.),vec3(1./2.2)),opacity);label=region;}
"""
GAUSS_VERT = """#version 430
layout(std430,binding=0) readonly buffer Field{float field[];};
layout(std430,binding=1) readonly buffer Indices{uint order[];};
uniform mat4 view,proj; uniform vec2 size; uniform vec3 eye;
out vec2 uv; flat out vec3 rgb; flat out float alpha;
vec3 coeff(int b,int i){int k=b+10+3*i;return vec3(field[k],field[k+1],field[k+2]);}
void main(){
 int b=int(order[gl_InstanceID])*58; vec3 pos=vec3(field[b],field[b+1],field[b+2]);
 vec3 c=(view*vec4(pos,1.)).xyz; vec4 clip=proj*vec4(c,1.);
 if(clip.w<=0.015 || abs(clip.x)>1.4*clip.w || abs(clip.y)>1.4*clip.w || clip.z>clip.w || field[b+9]<1./255.){gl_Position=vec4(2.,2.,2.,1.);return;}
 mat3 cov=mat3(field[b+3],field[b+4],field[b+5],field[b+4],field[b+6],field[b+7],field[b+5],field[b+7],field[b+8]);
 mat3 v=mat3(view); mat3 cv=v*cov*transpose(v);
 float z=-c.z;float fx=proj[0][0]*size.x/2.;float fy=proj[1][1]*size.y/2.;
 vec2 slope=clamp(c.xy/z,-1.3/vec2(proj[0][0],proj[1][1]),1.3/vec2(proj[0][0],proj[1][1]));
 vec3 jx=vec3(fx/z,0.,fx*slope.x/z),jy=vec3(0.,fy/z,fy*slope.y/z);
 float a=dot(jx,cv*jx)+.3, crossxy=dot(jx,cv*jy), d=dot(jy,cv*jy)+.3;
 float t=.5*(a+d), ds=length(vec2(.5*(a-d),crossxy));float l=t+ds;
 vec2 u=(abs(crossxy)>.00001)?normalize(vec2(crossxy,l-a)):(a>=d?vec2(1.,0.):vec2(0.,1.));
 uv=vec2((gl_VertexID%2==0)?-3.:3.,(gl_VertexID<2)?-3.:3.);
 vec2 dx=u*sqrt(max(l,.01)),dy=vec2(-u.y,u.x)*sqrt(max(t-ds,.01));
 clip.xy+=(dx*uv.x+dy*uv.y)*2./size*clip.w;gl_Position=clip;
 vec3 dir=normalize(pos-eye);float x=dir.x,y=dir.y,zz=dir.z;
 rgb=.5+.2820948*coeff(b,0)+.4886025*(-y*coeff(b,1)+zz*coeff(b,2)-x*coeff(b,3))
 +1.0925484*(x*y*coeff(b,4)-y*zz*coeff(b,5)-x*zz*coeff(b,7))
 +.3153916*(2.*zz*zz-x*x-y*y)*coeff(b,6)+.5462742*(x*x-y*y)*coeff(b,8)
 -.5900436*y*(3.*x*x-y*y)*coeff(b,9)+2.8906114*x*y*zz*coeff(b,10)
 -.4570458*y*(4.*zz*zz-x*x-y*y)*coeff(b,11)+.3731763*zz*(2.*zz*zz-3.*x*x-3.*y*y)*coeff(b,12)
 -.4570458*x*(4.*zz*zz-x*x-y*y)*coeff(b,13)+1.4453057*zz*(x*x-y*y)*coeff(b,14)-.5900436*x*(x*x-3.*y*y)*coeff(b,15);
 alpha=field[b+9];
}
"""
GAUSS_FRAG = """#version 430
in vec2 uv; flat in vec3 rgb; flat in float alpha;
layout(location=0) out vec4 color;layout(location=1) out uint label;
void main(){float a=alpha*exp(-.5*dot(uv,uv)); if(a<1./255.)discard;color=vec4(clamp(rgb,0.,1.),min(.99,a));label=0u;}
"""

def triangle_data(mesh):
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    offsets=np.cumsum(counts)-counts
    corners=np.concatenate([np.stack((offsets[counts>k+1],offsets[counts>k+1]+k,offsets[counts>k+1]+k+1),1) for k in range(1,int(counts.max())-1)])
    point_ids=indices[corners]
    points=np.asarray(mesh.GetPointsAttr().Get())[point_ids]
    normals=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    normals=np.broadcast_to(normals[:,None,:]/np.maximum(np.linalg.norm(normals,axis=1)[:,None,None],1e-12),points.shape)
    val=mesh.GetNormalsAttr().Get()
    interpolation=mesh.GetNormalsInterpolation()
    if val and interpolation in ('vertex','varying','faceVarying'):
        normals=np.asarray(val)[corners if interpolation=='faceVarying' else point_ids]
    uv=np.zeros((*points.shape[:2],2),np.float32)
    for pv in UsdGeom.PrimvarsAPI(mesh).GetPrimvars():
        if str(pv.GetTypeName()) not in ('texCoord2f[]','float2[]'): continue
        val=pv.ComputeFlattened()
        if val and pv.GetInterpolation() in ('vertex','varying','faceVarying'):
            uv=np.asarray(val)[corners if pv.GetInterpolation()=='faceVarying' else point_ids];break
    return np.concatenate([points,normals,uv],2).astype('f4')

class Raster:
    def __init__(self,stage,rig,splats):
        self.ctx=ctx=gl.create_standalone_context(require=430,backend='egl')
        print('GL_DEVICE',ctx.info['GL_RENDERER'],flush=True)
        assert 'NVIDIA' in ctx.info['GL_RENDERER']
        self.stage=stage;self.rig=rig;self.splats=splats
        self.mesh=ctx.program(vertex_shader=MESH_VERT,fragment_shader=MESH_FRAG)
        self.objects=[];self.fbos={};textures={}
        for p in stage.Traverse():
            if not p.IsA(UsdGeom.Mesh): continue
            mesh=UsdGeom.Mesh(p)
            if mesh.ComputeVisibility()=='invisible' or mesh.ComputePurpose() not in ('render','default'): continue
            geometry=triangle_data(mesh)
            material=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
            colors=mesh.GetDisplayColorAttr().Get()
            diffuse=tuple(colors[0]) if colors else (.5,.5,.5)
            texture=None
            alpha=1.;unlit=0.
            prim_name=str(p.GetPath()).lower()
            if 'working_surface/working_surface' in prim_name:
                diffuse=(.465,.546,.640);alpha=.62
            if material:
                mat_name=material.GetPrim().GetName()
                if mat_name=='Clear_PMMA___inner_sheet':alpha=.055
                elif mat_name=='Frosted_PMMA___long_backing':alpha=.53
                elif mat_name=='Acrylic_guards':alpha=.44
                if mat_name.startswith('Baked_'):unlit=1.
            if material:
                shader=material.ComputeSurfaceSource()[0]
                color=shader.GetInput('emissiveColor' if unlit else 'diffuseColor') if shader else None
                if color:
                    if color.Get() is not None: diffuse=tuple(color.Get())
                    conn=color.GetConnectedSource()
                    if conn:
                        asset=UsdShade.Shader(conn[0].GetPrim()).GetInput('file')
                        if asset and asset.Get():
                            path=asset.Get().resolvedPath
                            if path not in textures:
                                im=Image.open(path).convert('RGBA').transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                                textures[path]=ctx.texture(im.size,4,im.tobytes());textures[path].build_mipmaps()
                            texture=textures[path]
            vao=ctx.vertex_array(self.mesh,[(ctx.buffer(geometry.tobytes()),'3f 3f 2f','pos','normal','uv')])
            self.objects.append((p,vao,diffuse,texture,region_for(str(p.GetPath())),alpha,unlit))
        assert len(self.objects)>=32
        print('GL_MESHES',len(self.objects),'TEXTURES',list(textures),flush=True)
        if splats:
            field=stage.GetPrimAtPath('/World/RoomResidual')
            def attr(key):return np.asarray(field.GetAttribute(key).Get())
            xyz=attr('positions')
            cache=UsdGeom.XformCache()
            assert np.allclose(np.array(cache.GetLocalToWorldTransform(field)),np.eye(4))
            self.xyz=xyz.copy()
            q=attr('orientations')
            x,y,z,w=q.T
            rot=np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],1).reshape(-1,3,3)
            rot=rot*attr('scales')[:,None,:];cov=rot@rot.transpose(0,2,1)
            # The reconstructed room retains only the degree-zero colors in Residual.splat.
            coefficients=np.zeros((len(xyz),48),np.float32)
            source=attr('radiance:sphericalHarmonicsCoefficients').reshape(len(xyz),-1)
            coefficients[:,:source.shape[1]]=source
            entries=np.column_stack([xyz,cov[:,0,0],cov[:,0,1],cov[:,0,2],cov[:,1,1],cov[:,1,2],cov[:,2,2],attr('opacities'),coefficients]).astype('f4')
            self.field=ctx.buffer(entries.tobytes());self.field.bind_to_storage_buffer(0)
            self.gauss=ctx.program(vertex_shader=GAUSS_VERT,fragment_shader=GAUSS_FRAG)
            self.quads=ctx.vertex_array(self.gauss,[])
            self.order={};self.depth_key={}
            print('GL_GAUSSIANS',len(xyz),flush=True)
        for cam,v in rig['cameras'].items():
            size=tuple(v['size'])
            self.fbos[cam]=ctx.framebuffer([ctx.texture(size,4),ctx.texture(size,1,dtype='u4')],ctx.depth_renderbuffer(size))

    def observe(self,response, camera_yaw=0.):
        cache=UsdGeom.XformCache(); images={}
        transforms=[np.asarray(cache.GetLocalToWorldTransform(p),dtype='f4') for p,*_ in self.objects]
        for cam,path in self.rig['paths'].items():
            camera=UsdGeom.Camera(self.stage.GetPrimAtPath(path))
            pose=np.asarray(cache.GetLocalToWorldTransform(camera.GetPrim()))
            if camera_yaw and cam in ('wrist','shoulder_down'):
                co,si=np.cos(camera_yaw),np.sin(camera_yaw)
                pose[:3,:3]=np.array([[co,0,-si],[0,1,0],[si,0,co]])@pose[:3,:3]
            view=np.linalg.inv(pose)
            proj=np.asarray(camera.GetCamera(Usd.TimeCode.Default()).frustum.ComputeProjectionMatrix())
            fbo=self.fbos[cam];fbo.use();fbo.depth_mask=True;fbo.clear(.12,.12,.12,0,depth=1)
            self.ctx.enable_only(gl.DEPTH_TEST)
            def draw_group(transparent):
                items=zip(transforms,self.objects)
                if transparent:
                    items=sorted(items,key=lambda pair: (pair[0]@view)[3,2])
                for transform,(_,vao,diffuse,texture,region,alpha,unlit) in items:
                    if (alpha<1.)!=transparent:continue
                    self.mesh['alpha'].value=alpha
                    self.mesh['unlit'].value=unlit
                    self.mesh['mvp'].write((transform@view@proj).astype('f4').tobytes())
                    self.mesh['model'].write(transform.tobytes())
                    self.mesh['diffuse'].value=diffuse;self.mesh['region'].value=region
                    self.mesh['textured'].value=bool(texture)
                    if texture:texture.use()
                    vao.render()
            draw_group(False)
            if self.splats:
                program=self.gauss
                for name,mat in [('view',view),('proj',proj)]: program[name].write(mat.astype('f4').tobytes())
                program['eye'].value=tuple(pose[3,:3]);program['size'].value=fbo.size
                # Depth ordering depends on camera orientation only. Any rotation invalidates the cache.
                key=view[:3,2].astype('f4').tobytes()
                if self.depth_key.get(cam)!=key:
                    depth=self.xyz@view[:3,2].astype('f4')
                    indices=np.argsort(depth,kind='stable').astype('u4')
                    if cam not in self.order:self.order[cam]=self.ctx.buffer(indices.tobytes())
                    else:self.order[cam].write(indices.tobytes())
                    self.depth_key[cam]=key
                self.order[cam].bind_to_storage_buffer(1)
                self.ctx.enable(gl.BLEND);self.ctx.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
                fbo.depth_mask=False
                self.quads.render(mode=gl.TRIANGLE_STRIP,vertices=4,instances=len(self.xyz))
                fbo.depth_mask=True;self.ctx.disable(gl.BLEND)
            self.ctx.enable(gl.BLEND);self.ctx.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
            fbo.depth_mask=False;draw_group(True);fbo.depth_mask=True;self.ctx.disable(gl.BLEND)
            w,h=fbo.size
            rgba=np.frombuffer(fbo.read(components=4,alignment=1),np.uint8).reshape(h,w,4)[::-1]
            ids=np.frombuffer(fbo.read(components=1,attachment=1,dtype='u4'),np.uint32).reshape(h,w)[::-1]
            images[cam]=response[cam](rgba,dict(data=ids,info=dict(idToLabels={'1':'/World/Task/Board','2':'/World/Task/Pawn'})))
        return images
