"""Calibrated RGB post-pass for the isolated D415 profile.
All imagery sampled at runtime is static apart from the simulated camera pose and scene.
"""
from matte import *
from sorbonne.gauss import GAUSS_VERT,GAUSS_FRAG
from sorbonne.surround import detached
VS="""#version 430
out vec2 uv;
void main(){
    uv=vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
"""
CUBE="""#version 430
in vec2 uv;
out vec4 col;
uniform mat3 face[6],ray;
uniform sampler2DArray sky;
void main(){
    vec3 d=ray*vec3(gl_FragCoord.x-.5,719.5-gl_FragCoord.y,1.);
    vec3 b=abs(d);
    int f=b.x>b.y?(b.x>b.z?0:2):(b.y>b.z?1:2);
    if(d[f]<0.) f+=3;
    vec3 vs=face[f]*d;
    col=texture(sky,vec3(.5+vs.xy/vs.z*(504./1024.),float(f)));
}
"""
FS="""#version 430
in vec2 uv;
out vec4 outpix;
uniform sampler2D frame,mask,lens,plate,proxy;
uniform sampler2DArray anchors,depths;
uniform int kind,warp,idx,photo;
uniform float mixval;
uniform mat3 a,b,h;
uniform vec3 offA,offB;
const vec2 res=vec2(1920.,1080.);
vec3 sampleView(int id, vec3 ray,vec3 off){
    vec2 p=(ray.xy/ray.z+.5)/res;
    vec2 z=texture(depths,vec3(p,id)).rg;
    float t=((z.y>.15 && z.x>.25?z.x:2.5)-off.z)/ray.z;
    vec3 u=ray*t+off;
    p=(u.xy/u.z+.5)/res;
    return texture(anchors,vec3(p,id)).rgb;
}
void main(){
    vec3 f=texelFetch(frame,ivec2(gl_FragCoord.xy),0).rgb;
    outpix=vec4(f,1.);
    vec2 pos=warp==0?uv:(texelFetch(lens,ivec2(gl_FragCoord.xy),0).xy+.5)/textureSize(mask,0);
    pos.y=1.-pos.y;
    if(texture(mask,pos).r>0.)return;
    vec2 dp=1./textureSize(mask,0);
    float keep=0.;
    for(int y=-1;y<2;y++)for(int x=-1;x<2;x++)
      keep+=step(.001,texture(mask,pos+vec2(x,y)*dp).r);
    vec3 g;
    if(kind==0)g=texture(plate,uv).rgb;
    else if(kind==1){
        vec3 p=vec3(gl_FragCoord.xy-.5,1.);
        if(photo==2){
            vec3 q=h*p;
            g=texture(proxy,(q.xy/q.z+.5)/textureSize(proxy,0)).rgb;
        }else g=mix(sampleView(idx,a*p,offA),sampleView(idx+1,b*p,offB),mixval);
        if(photo==1){
            vec3 q=h*p;
            vec4 decal=texture(proxy,(q.xy/q.z+.5)/res);
            if(q.z>0.)g=mix(g,decal.rgb,decal.a);
        }
    }else{
        vec4 u=texture(plate,pos);g=f*(1.-u.a)+u.rgb*.86;
    }
    outpix=vec4(mix(g,f,min(.94,keep*.18)),1.);
}
"""
def matref(t):
    return K@t[:3,:3].T@np.column_stack(([1,0,0],[0,0,1],[0,-1.195,0]-t[:3,3]))
K=np.array(RIG['shoulder_down']['K']);KI=np.linalg.inv(K)
class Hybrid:
    def __init__(self,cfg,specs,responses,modes=('hybrid',),layer=False,full_wrist=False):
        self.layer=layer
        assert cfg.quality=='rtx-speed' and not cfg.led
        c=self.c=gl.create_standalone_context(require=430,backend='egl')
        self.mask=Matte(c,cfg,specs,responses)
        self.active=cfg.cameras
        self.views=v=read(data/'views.json')
        self.fb={};self.frames={};self.lens={};self.plates={}
        src=FS
        if layer:
            src=src.replace("texelFetch(frame,ivec2(gl_FragCoord.xy),0).rgb","vec3(0.)").replace("outpix=vec4(mix(g,f,min(.94,keep*.18)),1.);","float r=min(.94,keep*.18);outpix=vec4(g*(1.-r),r+(kind==2?(1.-r)*(1.-texture(plate,pos).a):0.));")
        self.p=p=c.program(vertex_shader=VS,fragment_shader=src)
        self.quad=c.vertex_array(p,[])
        for i,k in enumerate(['frame','mask','lens','plate','proxy','anchors','depths']):
            if k in p:p[k].value=i
        for k in cfg.cameras:
            size=tuple(RIG[k]['size'])
            self.fb[k]=c.framebuffer([c.texture(size,4)])
            self.frames[k]=c.texture(size,3)
            xy=responses[k].xy
            if xy.size:self.lens[k]=c.texture(size,2,np.ascontiguousarray(self.mask.maps[k],'f'),dtype='f4')
            if k in ('left','right'):
                for m in modes:
                    self.plates[k,m]=c.texture(size,3,np.load(data/('sensor_'+('hybrid' if m=='photo' else m))/(k+'.npy')))
        if 'shoulder_down' in self.active:
            anchors=sorted(x for x in v if x.startswith('a'))
            self.angles=np.array([v[x]['deg']for x in anchors])
            self.ta=np.array([v[x]['T']for x in anchors])
            self.colors={}
            if 'photo' in modes:
                self.pano=c.texture((4992,2048),3,np.load(data/'photo.npy'))
                self.pano.repeat_x=self.pano.repeat_y=False
                self.wide=np.load(data/'photo_matrix.npy')
            for m in set('difix' if m=='hybrid' else m for m in modes if m!='photo'):
                self.colors[m]=arr=c.texture_array((1920,1080,len(anchors)),3)
                arr.repeat_x=arr.repeat_y=False
                for j,name in enumerate(anchors):
                    arr.write(np.load(data/('sensor_'+m)/(name+'.npy')),viewport=(0,0,j,1920,1080,1))
            if self.colors:self.load_depth(c,anchors)
        if 'wrist' in self.active:self.load_wrist(c,v,full_wrist)
    def load_depth(self,c,anchors):
            self.z=c.texture_array((1920,1080,len(anchors)),2,dtype='f2')
            self.z.repeat_x=self.z.repeat_y=False
            for j,name in enumerate(anchors):
                self.z.write(np.load(data/(name+'_z.npy')),viewport=(0,0,j,1920,1080,1))
            self.proxy=c.texture((1920,1080),4,np.load(data/'proxy.npy'))
            self.proxy.repeat_x=self.proxy.repeat_y=False
            self.ref=matref(np.load(data/'shoulder_down_T.npy')[0])
    def load_wrist(self,c,v,full_wrist):
            self.sky=c.texture_array((2,2,6),4,bytes(96)) if full_wrist else c.texture_array((1024,1024,6),4,np.stack([np.load(data/f'cube{i}_color.npy') for i in range(6)]))
            self.sky.repeat_x=self.sky.repeat_y=False
            self.sp=sp=c.program(vertex_shader=VS,fragment_shader=CUBE)
            self.sq=c.vertex_array(sp,[]);sp['sky'].value=0
            sp['face'].write(np.float32([np.array(v[f'cube{i}']['T'])[:3,:3]for i in range(6)]).tobytes())
            self.wf=c.framebuffer([c.texture((1280,720),4)])
            self.gp=c.program(vertex_shader=GAUSS_VERT,fragment_shader=GAUSS_FRAG)
            self.gv=c.vertex_array(self.gp,[])
            g=np.load(ART/'surround/field.npy')
            g=g[detached(g[:,:3],.082)&(True if full_wrist else (np.load(data/'radius.npy')<1.55))]
            self.xyz=np.ascontiguousarray(g[:,:3]); self.cloud=c.buffer(g)
            self.ind=c.buffer(reserve=4*len(g))
            self.gp['size'].value=(1280,720)
            uniform(self.gp,'proj',projection(RIG['wrist']))
    def wrist(self,T):
        c=self.c;self.wf.use();c.enable_only(0);self.sky.use(0)
        uniform(self.sp,'ray',T[:3,:3]@np.linalg.inv(RIG['wrist']['K']))
        self.sq.render(vertices=3)
        view=flip@np.linalg.inv(T)
        d=self.xyz@np.float32(view[2,:3])+np.float32(view[2,3])
        use=np.flatnonzero(d<-.015)
        idx=use[np.argsort(np.int16(np.maximum(-32760,d[use]*3000)),kind='stable')].astype('u4')
        if len(idx):
            self.ind.write(idx)
            self.cloud.bind_to_storage_buffer(0);self.ind.bind_to_storage_buffer(1)
            uniform(self.gp,'view',view);self.gp['eye'].value=tuple(T[:3,3])
            c.enable_only(gl.BLEND);c.blend_func=(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA)
            self.gv.render(mode=gl.TRIANGLE_STRIP,vertices=4,instances=len(idx))
        return self.wf.color_attachments[0]
    def shoulder(self,T,m):
        p=self.p;photo=m=='hybrid'
        if m=='photo':
            self.pano.use(4);p['photo'].value=2
            uniform(p,'h',self.wide@np.linalg.inv(matref(T)))
            return
        self.colors['difix' if photo else m].use(5);self.z.use(6)
        self.proxy.use(4);p['photo'].value=int(photo)
        r=np.degrees(np.arctan2(-T[0,2],-T[1,2]))-self.angles[0]
        if not -.0001<=r<=len(self.ta)-.9999:raise ValueError('outside shoulder bake')
        i=max(0,min(int(r),len(self.ta)-2))
        p['idx'].value=i;p['mixval'].value=r-i
        for j,k in enumerate('ab'):
            ta=self.ta[i+j]
            rel=K@ta[:3,:3].T
            uniform(p,k,rel@T[:3,:3]@KI)
            p['off'+k.upper()].value=tuple(rel@(T[:3,3]-ta[:3,3]))
        if photo:uniform(p,'h',self.ref@np.linalg.inv(matref(T)))
    def draw(self,links,cams,objects,frames,modes=('hybrid',),labels=False):
        self.mask.pose(links,objects)
        result={m:{} for m in modes};masks={}
        p=self.p
        for k in self.active:
            T=cams[k];fb=self.fb[k]
            if k=='wrist':self.wrist(T).use(3)
            mask=self.mask.draw(k,T)
            if labels:masks[k]=self.mask.get(k)
            fb.use();self.c.enable_only(0)
            if not self.layer:
                self.frames[k].write(np.ascontiguousarray(frames[k]))
                self.frames[k].use(0)
            mask.use(1)
            p['warp'].value=int(k in self.lens)
            if k in self.lens:self.lens[k].use(2)
            for m in modes:
                if k=='wrist' and m!=modes[0]:
                    result[m][k]=result[modes[0]][k];continue
                kind=1 if k=='shoulder_down' else 2 if k=='wrist' else 0
                p['kind'].value=kind
                if kind==1:self.shoulder(T,m)
                if kind==0:self.plates[k,m].use(3)
                self.quad.render(vertices=3)
                n=4 if self.layer else 3
                result[m][k]=np.frombuffer(fb.read(components=n,alignment=1),'u1').reshape(fb.height,fb.width,n)
        return result,masks
    def close(self):
        self.c.release()
