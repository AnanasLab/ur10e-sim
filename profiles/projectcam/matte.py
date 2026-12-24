from sorbonne.model import *
from sorbonne.visual import records,projection
from sorbonne.gl import gl,uniform
from sorbonne.render import CameraResponse
from sorbonne.optics import Response
import cv2 as cv
data=ROOT/'data'
def optics(k):
    return Response(CameraResponse(k),read(ART/'optics/rtx-speed-off.json')[k])
flip=np.diag([1,-1,-1,1])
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

class Matte:
    def __init__(self,c,cfg,specs,responses):
        self.c=c; self.names=['']; rows=[];inds=[];n=0
        self.pr=c.program(vertex_shader=VERT,fragment_shader=FRAG)
        for r in records(cfg,specs):
            label=tag(r,specs)
            if not label:continue
            k=r['owner']
            if '/paddle_' in r['path'] and 'rocker' in specs:k='rocker'
            if k not in self.names:self.names.append(k)
            x=np.ascontiguousarray(r['data'][:,:3],'f')
            _,ix,sub=np.unique(x.view('V12').ravel(),return_index=True,return_inverse=True)
            v=np.empty((len(ix),5),'f')
            v[:,:3]=x[ix];v[:,3:]=[self.names.index(k),label]
            rows.append(v);inds.append(sub.astype('u4').ravel()+n);n+=len(v)
        self.mat=c.buffer(reserve=64*len(self.names))
        self.va=c.vertex_array(self.pr,[(c.buffer(np.vstack(rows)),'3f 1f 1f','pos','index','mark')],c.buffer(np.concatenate(inds)))
        self.targets={};self.maps={}
        for k,r in responses.items():
            size=tuple(RIG[k]['size'])
            tex=c.texture(size,1);tex.filter=(gl.NEAREST,gl.NEAREST)
            tex.repeat_x=tex.repeat_y=False
            self.targets[k]=c.framebuffer([tex],c.depth_renderbuffer(size))
            self.maps[k]=cv.convertMaps(r.xy,None,cv.CV_16SC2,nninterpolation=True)[0] if r.xy.size else None
    def pose(self,links,obj):
        t=np.stack([links[k] if k in links else obj[k]['pose'] if k else I for k in self.names])
        self.mat.write(np.ascontiguousarray(t.transpose(0,2,1),'f'))
        self.mat.bind_to_storage_buffer(3)
    def draw(self,k,T):
        fb=self.targets[k];fb.use();self.c.enable_only(gl.DEPTH_TEST)
        fb.clear(0,0,0,0,depth=1)
        uniform(self.pr,'vp',projection(RIG[k])@flip@np.linalg.inv(T))
        self.va.render()
        return fb.color_attachments[0]
    def get(self,k):
        fb=self.targets[k]
        arr=np.frombuffer(fb.read(components=1,alignment=1),'u1').reshape(fb.height,fb.width)[::-1]
        m=self.maps[k]
        return cv.remap(arr,m,None,cv.INTER_NEAREST,borderMode=cv.BORDER_REPLICATE) if m is not None else arr.copy()

