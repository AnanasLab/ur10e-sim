# Adapted from PhysicalIsaac raster.py. SH3 in the ply convention.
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
