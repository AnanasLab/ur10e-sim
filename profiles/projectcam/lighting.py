"""Soft room occlusion from a low-discrepancy set of overhead directions. Offline voxel bake."""
from matte import *
from pathlib import Path
src=np.load(ROOT/'data/room.npz')
c=gl.create_standalone_context(require=430,backend='egl')
pr=c.program(vertex_shader="""#version 430
uniform vec2 slope;
in vec3 p;in vec2 tc;out vec2 uv;
void main(){
    gl_Position=vec4((p.xy-slope*p.z+vec2(1.40,3.8))/vec2(4.05,6.45),(.55-p.z)*.735,1.);
    uv=tc;
}""",fragment_shader="""#version 430
uniform sampler2D diffuse;
in vec2 uv;
out float z;
void main(){
    if(texture(diffuse,uv).a<.45)discard;
    z=gl_FragCoord.z;
}""")
items=[]
for n in src.files:
    if not n.startswith('mesh_'):continue
    k=n[5:];im=src[k]
    tex=c.texture((im.shape[1],im.shape[0]),im.shape[2],im,alignment=1)
    v=src[n]
    # Do not let the ceiling truncate the light itself.
    v=v.reshape(-1,3,8)
    v=v[v[:,:,2].min(axis=1)<1.86]
    if len(v):items.append((c.vertex_array(pr,[(c.buffer(np.ascontiguousarray(v)),'3f 2f 12x','p','tc')]),tex))

depth=c.texture((1024,1536),1,dtype='f4')
f=c.framebuffer([depth],c.depth_renderbuffer(depth.size))
depth.filter=(gl.NEAREST,gl.NEAREST)
dim=(192,384,112)
grid=c.texture3d(dim,1,dtype='f4')
calc=c.compute_shader("""#version 430
layout(local_size_x=8,local_size_y=8,local_size_z=2)in;
layout(r32f,binding=1) uniform image3D acc;
uniform sampler2D z;
uniform vec2 slope;
uniform int j;
void main(){
    ivec3 idx=ivec3(gl_GlobalInvocationID);
    vec3 p=(vec3(idx)+.5)/vec3(imageSize(acc))*vec3(5.,9.75,2.85)+vec3(-3.9,-8.7,-.9);
    vec2 uv=.5+.5*(p.xy-slope*p.z+vec2(1.40,3.8))/vec2(4.05,6.45);
    float v=.5+.5*(.55-p.z)*.735;
    float covered=smoothstep(.002,.017,v-textureLod(z,uv,0).r);
    float a=j==0?0.:imageLoad(acc,idx).r;
    imageStore(acc,idx,vec4(a+covered));
}""")
grid.bind_to_image(1,read=True,write=True)
calc['z'].value=0
N=96
for i in range(N):
    t=i*2.39996323;r=1.05*np.sqrt((i+.5)/N)
    slope=float(r*np.cos(t)),float(r*np.sin(t))
    f.use();c.enable_only(gl.DEPTH_TEST)
    f.clear(1.,1.,1.,1.,depth=1.)
    pr['slope'].value=slope
    for v,t in items:t.use(0);v.render()
    depth.use(0);calc['j'].value=i;calc['slope'].value=slope
    calc.run(dim[0]//8,dim[1]//8,dim[2]//2);c.memory_barrier()
v=np.frombuffer(grid.read(),'f').reshape(dim[::-1])
np.save(ROOT/'data/light.npy',np.uint8(np.clip(v*(255/N),0,255)))
print('light',v.min(),v.max(),v.mean())
