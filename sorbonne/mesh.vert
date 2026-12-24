#version 430
layout(std430,binding=3) readonly buffer Matrices { mat4 model[]; };
uniform mat4 vp;
in vec3 pos,nrm,albedo,code;
in vec2 uv;
in float index;
out vec3 world,norm,col;
flat out vec3 props;
out vec2 st;
void main(){
    mat4 m=model[int(index+.5)];
    vec4 p=m*vec4(pos,1.);
    world=p.xyz;
    norm=mat3(m)*nrm;
    col=albedo;
    st=uv;
    props=code;
    gl_Position=vp*p;
}
