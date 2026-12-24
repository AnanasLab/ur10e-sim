#version 430
layout(std430,binding=5) readonly buffer Feet{ vec4 foot[]; };
uniform int pieceCount;
uniform vec3 eye,roomGains;
uniform mat4 shadowVP;
uniform sampler2DShadow shadow;
uniform sampler2D tex,mirrorTex,coatTex;
uniform vec4 secondary,coatParams,boardPlane;
uniform bool coatPass,coatActive;
uniform bool textured,led,soft,reflectPass;
uniform vec3 lamp[5],lampSizePower[5];
uniform vec4 ledPose[3];
uniform float varnish,stripPower;
uniform vec4 surface,controls,glaze,boardStyle,reflections,extraLight,materials,room;
uniform vec2 viewport;
in vec3 world,norm,col;
flat in vec3 props;
in vec2 st;
out vec4 color;
// @optics
float shadowLevel(vec3 N){
    vec4 q=shadowVP*vec4(world+N*.00075,1.);
    vec3 uvw=.5+.5*q.xyz/q.w;
    if(any(greaterThanEqual(abs(uvw-.5),vec3(.497))))return 1.;
    if (!soft) return texture(shadow,uvw);
    float vis=0.;
    for(int x=-2;x<=2;x++)for(int y=-2;y<=2;y++)vis+=texture(shadow,uvw+vec3(vec2(x,y)*.00165,0.));
    return vis*.04;
}
float rect(vec2 z,vec2 size,float a){
    // Integral of a Gaussian lobe over the rectangular emitter.
    vec2 l=clamp((abs(z)-size*.5)/a,-4.,4.);
    vec2 h=clamp((abs(z)+size*.5)/a,-4.,4.);
    vec2 w=.5*(tanh(.797885*h*(1.+.044715*h*h))-tanh(.797885*l*(1.+.044715*l*l)));
    return w.x*w.y;
}
float localOcclusion(){
    float occ=0.;
    for(int i=0;i<pieceCount;i++){
        vec3 d=world-foot[i].xyz;
        float q=dot(d,d)/(foot[i].w*foot[i].w);
        occ+=exp(-.67*q);
    }
    return exp(-.75*occ);
}
float spread(vec3 H,vec3 key,float width){
    float delta=max(0.,1.-dot(H,key));
    return exp(-delta/max(width*width,.001));
}
void main(){
    if(reflectPass && dot(surface,vec4(world,1.))<.0005)discard;
    if(coatPass){
        if(dot(boardPlane,vec4(world,1.))<.00024 || props.x==1. || props.x==2.)discard;
        color=vec4(clamp(col,0.,1.),1.);
        return;
    }
    vec3 V=normalize(eye-world),N=normalize(norm);
    if(dot(V,N)<0.)N=-N;
    vec3 H=reflect(-V,N);
    float code=props.x;
    float alpha=props.y;
    float rough=props.z;
    vec3 c=col;
    if(textured){
        vec4 t=texture(tex,st);
        if(t.a<.08)discard;
        c=pow(t.rgb,vec3(2.2));
    }
    if(code==1.){color=vec4(pow(c,vec3(1./2.2))*room.rgb*roomGains[int(props.z+.5)],1.);return;}
    if(code==6. && led){color=vec4(.992,1.,1.,1.);return;}
    bool board=(code==2.),table=(code==3.),glass=alpha<.999;
    bool piece=(code==7.),metal=(code==8.);
    if(table)alpha=glaze.x;
    if(code==4.)alpha=glaze.y;
    if(code==5.)alpha=glaze.z;
    if(code==12.)alpha=glaze.w;
    if(board)c=c*boardStyle.rgb+materials.z*vec3(.83,.78,.62);
    if(piece)c*=mix(vec3(1.,.945,.84),vec3(1.),step(.06,c.r)*.2);
    if(metal)c*=room.w;
    if(code==4.)c*=.22;
    if(code==11.)c*=vec3(1.13,.97,.94);
    if(glass && code!=4.)c*=(table?controls.w:materials.x)*vec3(1.05,1.,.955);
    float sun=shadowLevel(N);
    vec3 key=normalize(lamp[0]-world);
    float direct=clamp(dot(N,key),0.,1.);
    float light=controls.x*(.81+.28*N.z)+controls.y*(direct*mix(.19,1.,sun)
                  +.16*max(0.,dot(N,normalize(lamp[2]-world)))+.093*max(0.,dot(N,normalize(lamp[3]-world))));
    vec3 lighting=vec3(light);
    if(led){
        float gain=0.;
        for(int i=0;i<3;i++){
            vec3 A=ledPose[i].xyz;
            vec3 axis=(i==0)?vec3(1,0,0):vec3(0,0,1);
            vec3 d=A+axis*clamp(dot(world-A,axis),-.5*ledPose[i].w,.5*ledPose[i].w)-world;
            float nl=max(0.,dot(N,normalize(d)));
            gain+=nl*extraLight.x/(.25+dot(d,d));
        }
        lighting+=stripPower*vec3(.9,.96,1.)*gain;
    }
    if(board&&soft&&!reflectPass)lighting*=localOcclusion();
    vec3 result=c*lighting;
    if(code==9.) result=c*.97;
    float spec=0.;
    if(code>=16.){
        // Use the NVIDIA parameters with the existing lights and an approximate
        // diffuse environment. Only Isaac evaluates the original OmniPBR MDL.
        float metallic=clamp(code-16.,0.,1.);
        vec3 F0=mix(vec3(.04),c,metallic);
        vec3 F=F0+(max(vec3(1.-rough),F0)-F0)*pow(1.-clamp(dot(N,V),0.,1.),5.);
        float up=smoothstep(-.4,.95,H.z);
        vec3 env=mix(vec3(.07,.067,.065),vec3(.69,.73,.81),up);
        env=mix(env,vec3(.35,.36,.38),rough*rough);
        float specL=0.;
        for(int i=0;i<5;i++){
            vec3 L=normalize(lamp[i]-world);
            float a2=max(.002,pow(rough,4.));
            float D=a2/(3.14159265*pow(1.+(a2-1.)*pow(max(dot(N,normalize(V+L)),0.),2.),2.));
            float NoV=clamp(dot(N,V),.001,1.),NoL=max(dot(N,L),0.);
            float k=pow(rough+1.,2.)*.125;
            float vis=.25/(mix(NoV,1.,k)*mix(NoL,1.,k));
            specL+=(i==0?sun:.45)*D*vis*NoL*.29;
        }
        result=(1.-metallic)*(1.-F)*c*lighting+F*(env+specL);
    }else if(board||table||glass){
        if(H.z>.08){
            for(int i=0;i<5;i++){
                float len=(lamp[i].z-world.z)/H.z;
                vec2 d=world.xy+len*H.xy-lamp[i].xy;
                float width=board?varnish*varnish*len*1.52:max(.017,rough*rough*len*.6);
                vec2 size=lampSizePower[i].xy;
                spec+=rect(d,size,width)*lampSizePower[i].z;
                if(i==1 && coatParams.x>0.){
                    vec2 offset=world.xy+len*H.xy-secondary.xy;
                    spec+=rect(offset,secondary.zw,width)*lampSizePower[i].z*coatParams.x;
                }
            }
        }
        spec*=board?boardStyle.a:reflections.x;
        if(!board&&!table)spec*=materials.y;
#ifdef STUDIO
        if(table&&!reflectPass&&diffuseTrim.x>0.)spec=diffusers(H);
#endif
        if(led){
            float line=0.;
            for(int i=0;i<3;i++){
                vec3 T=ledPose[i].xyz-world;
                float len=(i==0)?T.z/H.z:T.x/H.x;
                if(len>.0 && len<10.){
                    vec3 R=len*H-T;
                    float sigma=board?.065*len:.0065;
#ifdef STUDIO
                    if(!board)sigma=railLight.w;
#endif
                    line+=rect(i==0?R.xy:R.zy,vec2(ledPose[i].w,.014),sigma);
                }
            }
            #ifdef STUDIO
            if(!board)line*=table?railLight.y:railLight.z;
#endif
            spec+=stripPower*line*(board?extraLight.y:extraLight.z);
        }
        float grazing=pow(1.-clamp(abs(dot(N,V)),0.,1.),4.);
        if(board){
            if(coatActive&&!reflectPass){
                // Directional visibility of the glossy lobe from the virtual eye.
                vec2 m=gl_FragCoord.xy/viewport;
                vec4 r=textureLod(coatTex,m,coatParams.z);
                spec*=1.-r.a*coatParams.y;
                spec*=1.+coatParams.w*pow(1.-clamp(dot(N,V),0.,1.),2.);
                result+=.021*r.rgb;
            }
            result+=vec3(.97,.98,1.)*spec*mix(controls.z,1.,sun);
        }
        #ifdef STUDIO
        else if(!reflectPass&&glass){
            vec4 coated=acrylic(result,vec3(.95,.98,1.)*spec,N,V,code,alpha);
            result=coated.xyz;alpha=coated.w;
        }
        else result+=vec3(.95,.98,1.)*spec;
        if(false){
#else
        else result+=vec3(.95,.98,1.)*spec;
        if(table&&soft){
#endif
            vec4 r=texture(mirrorTex,gl_FragCoord.xy/viewport);
            float blend=clamp(reflections.w*(.53+grazing*1.5)*r.w,0.,.75);
            result=mix(result,pow(r.rgb,vec3(2.2)),blend);
        }
#ifndef STUDIO
        if(glass){
            if(code==4.)result*=.84;
            alpha=clamp(alpha+grazing*.14+min(1.,spec)*.59,.01,1.);
        }
#endif
    }else{
        float highlight=0.;
        for(int i=0;i<3;i++){
            vec3 d=normalize(lamp[i]-world);
            highlight+=spread(H,d,.095+.21*rough)*(.22-.16*rough)*(i==0?sun:.43);
        }
        float edge=pow(1.-clamp(abs(dot(N,V)),0.,1.),4.);
        result+=(piece?reflections.y:reflections.z)*(highlight+vec3(.047)*edge);
        if(piece){
            float d=clamp(1.15+1.02*N.z,.46,1.14);
            result*=d*materials.w;
        }
        if(metal){
            float t=clamp(.53+.45*H.z+.09*sin(H.x*15.),.09,.98);
            result=mix(result,c*t,.49)+vec3(.13)*highlight;
        }
        if(led&&piece){
            vec3 v=normalize(ledPose[0].xyz-world);
            result+=vec3(.93,.97,1.)*.33*spread(H,v,.088)*extraLight.w;
        }
#ifdef STUDIO
        result=coating(result,c,code,H,N,V,highlight);
#endif
    }
    color=vec4(pow(clamp(result,0.,1.),vec3(1./2.2)),alpha);
}
