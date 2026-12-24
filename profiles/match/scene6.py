"""Per-sensor kinematic replay in Studio. No reference pixels enter the renderer."""
from source6 import *
import cv2 as cv
from sorbonne.model import Config,RIG,objects,cameras
from sorbonne.render import Renderer
from sorbonne.visual import records,projection
from sorbonne.gl import gl,uniform
from types import SimpleNamespace
from pathlib import Path
classes=['room','board','white','black','clock','table','wall','frame','robot','pad','led','clear']
def tag(r,spec):
    k=r['owner'];m=r['material']
    if k=='board':return 1
    if k in ('clock','rocker'):return 4
    if k.startswith('piece_'):return 2 if spec[k]['symbol'].isupper() else 3
    if m=='RobotiqPads':return 9
    if k:return 8
    if m=='Acrylic_base':return 5
    if m in ('Acrylic_guards','Frosted_PMMA___long_backing'):return 6
    if m=='Clear_PMMA___inner_sheet':return 11
    if m=='strip':return 10
    if m.startswith('Baked_')or m in ('Carpet','Archive_Ceiling_diffusers'):return 0
    return 7
VERT="""#version 430
layout(std430,binding=3) readonly buffer Matrices { mat4 model[]; };
in vec3 pos;
in float index;
in float mark;
uniform mat4 vp;
flat out float id;
void main(){
    gl_Position=vp*model[int(index+.5)]*vec4(pos,1.);
    id=mark;
}
"""
FRAG="""#version 430
flat in float id;
out float label;
void main(){label=id*(1./255.);}
"""
class Geometry:
    def __init__(self,dev,meshes,spec,response,k):
        c=dev.ctx
        self.dev=dev
        self.k=k
        self.rig=RIG[k]
        self.w,self.h=self.rig['size']
        self.fb=c.simple_framebuffer((self.w,self.h),components=1,dtype='f1')
        self.program=c.program(vertex_shader=VERT,fragment_shader=FRAG)
        rows=[]
        for r in meshes:
            lbl=tag(r,spec)
            if not lbl:continue
            arr=np.empty((len(r['data']),5),'f')
            arr[:,:3]=r['data'][:,:3]
            arr[:,3]=dev.owners.index(r['owner'])
            arr[:,4]=lbl
            rows.append(arr)
        self.buf=c.buffer(np.vstack(rows))
        self.vao=c.vertex_array(self.program,[(self.buf,'3f 1f 1f','pos','index','mark')])
        self.P=projection(self.rig)@np.diag([1,-1,-1,1])
        self.remap=None
        if response.xy.size:
            self.remap=cv.convertMaps(response.xy,None,cv.CV_16SC2,nninterpolation=True)[0]
    def draw(self,camera):
        # Single-sample ID at the same pixel centres and Z test, including clear sheets.
        # Reuse the exact set of object matrices last uploaded by the RGB pass.
        c=self.dev.ctx
        self.fb.use()
        c.enable_only(gl.DEPTH_TEST)
        self.fb.depth_mask=True
        self.fb.clear(0.,0.,0.,0.,depth=1.)
        self.dev.matrices.bind_to_storage_buffer(3)
        uniform(self.program,'vp',self.P@np.linalg.inv(camera))
        self.vao.render()
        raw=np.frombuffer(self.fb.read(components=1,alignment=1),np.uint8).reshape(self.h,self.w)[::-1]
        if self.remap is None:return np.ascontiguousarray(raw)
        return cv.remap(raw,self.remap,None,cv.INTER_NEAREST,borderMode=cv.BORDER_REPLICATE)
class Rig:
    def __init__(self,k,folder='path',masks=True,retain=False):
        cv.setNumThreads(1)
        self.folder=Path(folder)
        layout=load(self.folder/'layout.json')
        self.track=np.load(self.folder/(k+'.npy'),mmap_mode='r')
        self.k=k
        self.links=layout['links']
        self.props=layout['objects']
        cfg=Config(quality='studio',chess=True,led=False,cameras=(k,))
        self.cfg=cfg
        meta=load(self.folder/'trace.json')
        assert cfg.led is False and RIG[k]['size']==list(sizes[k])
        render=Renderer(SimpleNamespace(cfg=cfg,quality=cfg.quality,led=cfg.led))
        self.render=render
        self.dev=dev=render.device
        self.spec=spec=objects(cfg,dict(clock_pressed='right',pieces={sq:dict(x=0.,y=0.,symbol=meta['pieces'][sq])for sq in layout['order']}))
        meshes=[]
        for r in records(cfg,spec):
            if '/paddle_'in r['path']:r=dict(r,owner='rocker')
            meshes.append(r)
        assert set(spec)|{'rocker'}==set(self.props)
        dev.make(meshes)
        assert 'rocker'in dev.owners
        self.mask=Geometry(dev,meshes,spec,render.responses[k],k) if masks else None
        if retain:self.meshes=meshes
        self.loaded=None
    def frame(self,n):
        sample=self.track[n]
        links=dict(zip(self.links,sample))
        obj={k:{'pose':pose}for k,pose in zip(self.props,sample[len(self.links):])}
        cs=cameras(links)
        self.pose=links,cs,obj
        self.loaded=n
        return self.render.capture(links,cs,obj)[1][self.k]
    def labels(self):
        assert self.mask and self.loaded is not None
        return self.mask.draw(self.pose[1][self.k])
    def close(self):self.render.close()
class Reference:
    """Seek with explicit packet PTS. Stream starts two decode slots after zero on this recorder."""
    def __init__(self,k):
        self.k=k
        self.part=None;self.c=None;self.current=None
        self.edges=np.cumsum([0]+[b-a for a,b in e['ranges']])
    def read(self,i):
        import av
        part=int(np.searchsorted(self.edges,i,side='right')-1)
        raw=int(i-self.edges[part]+e['ranges'][part][0])
        if part!=self.part or self.current!=i-1:
            self.close()
            self.part=part
            self.c=av.open(str(src[part]/(names[self.k]+'.mp4')),options={'threads':'1'})
            self.v=v=self.c.streams.video[0];v.thread_count=1
            assert v.average_rate==FPS
            self.unit=int(1/v.time_base/FPS)
            assert self.unit*v.time_base*FPS==1
            self.t0=v.start_time
            self.c.seek(max(self.t0,self.t0+(raw-3)*self.unit),stream=v,backward=True)
            self.frames=self.c.decode(v)
        target=self.t0+raw*self.unit
        fr=next(self.frames)
        while fr.pts<target:fr=next(self.frames)
        assert fr.pts==target,(i,raw,part,fr.pts,target)
        self.current=i
        return fr.to_ndarray(format='rgb24')
    def close(self):
        if self.c:self.c.close()
        self.c=None;self.current=None;self.part=None

