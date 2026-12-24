"""Project registered geometry and optional far-field Gaussian residuals."""
from .gauss import GAUSS_VERT,GAUSS_FRAG
from .bake_matte import *
VS="""#version 430
uniform mat4 vp;
in vec3 p;in vec3 st;in float gain;
out vec3 uv;out float power;
void main(){
    gl_Position=vp*vec4(p,1.);
    power=gain;uv=st;
}
"""
FS="""#version 430
uniform sampler2D diffuse;

in vec3 uv;in float power;
out vec4 outpix;
void main(){
    vec2 p=uv.xy/uv.z;
    if(min(p.x,p.y)<0.||max(p.x,p.y)>1.)discard;
    vec4 texel=texture(diffuse,p);
    if(texel.a<.1)discard;
    vec3 rgb=texel.rgb*power;

    outpix=vec4(rgb,texel.a);
}
"""
quad="""#version 430
void main(){
 vec2 uv=vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);
 gl_Position=vec4(uv*2.-1.,0.,1.);
}
"""
compose="""#version 430
uniform sampler2D scene,mask,lens;
uniform int warp;
out vec4 pix;
void main(){
    vec2 p=gl_FragCoord.xy;
    if(warp!=0)p=texelFetch(lens,ivec2(p),0).xy+.5;
    ivec2 s=textureSize(mask,0);
    vec2 uv=vec2(p.x,float(s.y)-p.y)/s;
    pix=vec4(0.,0.,0.,1.);
    if(texture(mask,uv).r>0.)return;
    vec2 shift=(vec2(textureSize(scene,0))-vec2(s))*.5;
    vec2 screen=(vec2(p.x,float(s.y)-p.y)+shift)/vec2(textureSize(scene,0));
    vec2 d=1./vec2(textureSize(scene,0));
    vec3 bg=texture(scene,screen).rgb*.52;
    bg+=.12*(texture(scene,screen+vec2(d.x,0)).rgb+texture(scene,screen-vec2(d.x,0)).rgb+texture(scene,screen+vec2(0,d.y)).rgb+texture(scene,screen-vec2(0,d.y)).rgb);

    float keep=0.;
    for(int y=-1;y<2;y++)for(int x=-1;x<2;x++)
      keep+=step(.001,texture(mask,uv+vec2(x,y)/s).r);
    float a=min(.95,keep*.18);
    float alpha=texture(scene,screen).a;
    pix=vec4(bg*(1.-a),1.-(1.-a)*alpha);
}
"""
class Project:
    def __init__(self,cfg,specs,responses):
        c=self.c=gl.create_standalone_context(require=430,backend='egl')
        self.active=cfg.cameras
        self.mask=Matte(c,cfg,specs,responses)
        self.pr=pr=c.program(vertex_shader=VS,fragment_shader=FS)
        pr['diffuse'].value=0

        self.pc=pc=c.program(vertex_shader=quad,fragment_shader=compose)
        pc['scene'].value=0;pc['mask'].value=1;pc['lens'].value=2
        self.quad=c.vertex_array(pc,[])
        self.splat_count=0
        if cfg.background=='hybrid':
            points=np.load(ROOT/'data/far.npy')
            assert points.shape[1]==58 and points.dtype==np.float32
            self.xyz=points[:,:3].copy()
            self.splat_count=len(points)
            self.cloud=c.buffer(points)
            self.order=c.buffer(reserve=4*len(points))
            frag=GAUSS_FRAG.replace('layout(location=1) out uint label;','').replace('label=0u;','')
            self.gp=c.program(vertex_shader=GAUSS_VERT,fragment_shader=frag)
            self.gv=c.vertex_array(self.gp,[])
        self.redraws={k:0 for k in responses}
        rng=np.random.default_rng(cfg.appearance_seed)
        self.material_gains={}
        src=np.load(ROOT/'data/direct.npz');self.va=[]
        for n in src.files:
            if not n.startswith('mesh_'):continue
            k=n[5:];im=src[k]
            if cfg.appearance_seed is not None:
                family=k.split('_')[0]
                if family not in self.material_gains:
                    self.material_gains[family]=rng.uniform(.94,1.06)
                im[...,:3]=np.uint8(np.clip(im[...,:3]*self.material_gains[family],0,255))
            tex=c.texture((im.shape[1],im.shape[0]),im.shape[2],im,alignment=1)
            tex.build_mipmaps();tex.anisotropy=8.
            tex.repeat_x=tex.repeat_y=False
            v=c.vertex_array(pr,[(c.buffer(src[n]),'3f 3f 1f','p','st','gain')])
            self.va.append((v,tex))
        src.close()
        self.rooms={};self.frames={};self.lens={};self.cache={}
        for k,r in responses.items():
            size=tuple(RIG[k]['size'])
            padded=tuple(d+48 for d in size)
            tex=c.texture(padded,4);tex.repeat_x=tex.repeat_y=False
            self.rooms[k]=(c.simple_framebuffer(padded,components=4,samples=4),c.framebuffer([tex]))
            self.frames[k]=c.framebuffer([c.texture(size,4)])
            if r.xy.size:
                xy=np.float32(self.mask.maps[k]);x,y=xy.transpose(2,0,1)
                edge=(x<=0)|(y<=0)|(x>=size[0]-1)|(y>=size[1]-1)
                j,i=np.nonzero(edge);mat=np.array(RIG[k]['K'])
                uv=cv.undistortPoints(np.float32(np.column_stack((i,j)))[:,None,:],mat,np.array(RIG[k]['D']),P=mat)
                xy[edge]=uv[:,0]
                self.lens[k]=c.texture(size,2,xy,dtype='f4')
    def residual(self,ms,view,p,eye):
        depth=self.xyz@np.float32(view[2,:3])+np.float32(view[2,3])
        use=np.flatnonzero(depth<-.025)
        if not len(use):return
        ids=use[np.argsort(depth[use],kind='stable')].astype('u4')
        self.order.write(ids)
        self.cloud.bind_to_storage_buffer(0)
        self.order.bind_to_storage_buffer(1)
        uniform(self.gp,'view',view)
        uniform(self.gp,'proj',p)
        self.gp['size'].value=ms.size
        self.gp['eye'].value=tuple(eye)
        ms.depth_mask=False
        try:self.gv.render(mode=gl.TRIANGLE_STRIP,vertices=4,instances=len(ids))
        finally:ms.depth_mask=True

    def room(self,k,T):
        ms,fb=self.rooms[k]
        if k not in self.cache or not np.array_equal(T,self.cache[k]):
            self.redraws[k]+=1
            ms.use();self.c.enable_only(gl.DEPTH_TEST|gl.BLEND)
            self.c.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA
            ms.clear(.0,.0,.0,.0,depth=1.)
            w,h=RIG[k]['size']
            pad=np.diag([w/(w+48),h/(h+48),1,1])


            uniform(self.pr,'vp',pad@projection(RIG[k])@flip@np.linalg.inv(T))

            for v,tex in self.va:
                tex.use(0);v.render()
            if self.splat_count:
                self.residual(ms,flip@np.linalg.inv(T),pad@projection(RIG[k]),T[:3,3])
            self.c.copy_framebuffer(fb,ms)
            self.cache[k]=T.copy()
        return fb.color_attachments[0]
    def draw(self,links,cams,objects):
        self.mask.pose(links,objects)
        layers={}
        for k in self.active:
            scene=self.room(k,cams[k])
            tex=self.mask.draw(k,cams[k])
            fb=self.frames[k];fb.use();self.c.enable_only(0)
            scene.use(0);tex.use(1)
            self.pc['warp'].value=int(k in self.lens)
            if k in self.lens:self.lens[k].use(2)
            self.quad.render(vertices=3)
            layers[k]=np.frombuffer(fb.read(components=4,alignment=1),'u1').reshape(fb.height,fb.width,4)
        return layers
    def close(self):
        self.c.release()

