// Optional planar mirrors are rendered every frame, from the actual pose of the camera.
uniform mat4 standFrame,boardFrame,clockFrame;
uniform bool presentBoard,presentClock,hasMirrors;
uniform vec3 extents;
uniform vec4 bounds[4],wallStyle,baseStyle,occlusion,finish,railLight,tint,trimTone;
uniform vec4 panelFootprint[9],diffuseTrim,through;
uniform vec3 panelLight[9];
float rect(vec2 z,vec2 size,float a);
float diffusers(vec3 H){
    if(H.z<.1)return 0.;
    float spec=0.;
    for(int j=0;j<9;j++){
        vec4 f=panelFootprint[j];
        float t=(panelLight[j].z-world.z)/H.z;
        if(t<=0.)continue;
        vec2 d=world.xy+t*H.xy-panelLight[j].xy;
        float gain=j==1?diffuseTrim.y:(j==2||j==3)?diffuseTrim.z:1.;
        float width=max(.004,f.w*diffuseTrim.w*t/2.75);
        spec+=gain*f.z*rect(d,f.xy,width);
    }
    return spec*diffuseTrim.x;
}
uniform sampler2D glassMirror0,glassMirror1,glassMirror2,glassMirror3,behind;
float distanceBox(vec3 p,vec3 b){
    vec3 d=abs(p)-b;
    return length(max(d,vec3(0)))+min(max(d.x,max(d.y,d.z)),0.);
}
float rectangularOcclusion(){
    vec4 P=vec4(world,1.);
    float d=100.;
    if(presentBoard)d=distanceBox((boardFrame*P).xyz,extents);
    if(presentClock)d=min(d,distanceBox((clockFrame*P).xyz,vec3(.0675,.0465,.020)));
    return exp(-max(d,0.)/occlusion.y);
}
vec4 readMirror(int k,vec2 uv,float lod){
    if(!hasMirrors)return vec4(0.);
    if(k==0)return textureLod(glassMirror0,uv,lod);
    if(k==1)return textureLod(glassMirror1,uv,lod);
    if(k==2)return textureLod(glassMirror2,uv,lod);
    return textureLod(glassMirror3,uv,lod);
}
float nearestWall(vec4 P,out int winner,out float nextD){
    float d=10.;nextD=10.;winner=0;
    for(int k=0;k<4;k++){
        float t=abs(dot(P,bounds[k]));
        if(t<d){nextD=d;d=t;winner=k;}
        else nextD=min(nextD,t);
    }
    return d;
}
float railIrradiance(vec3 N){
    if(!led)return 0.;
    float result=0.;
    for(int j=0;j<3;j++){
        vec3 A=ledPose[j].xyz;
        vec3 axis=(j==0)?vec3(1,0,0):vec3(0,0,1);
        vec3 d=A+axis*clamp(dot(world-A,axis),-.5*ledPose[j].w,.5*ledPose[j].w)-world;
        float diffuse=.20+.80*abs(dot(N,normalize(d)));
        float focus=.25+.75*max(0.,-normalize(d).y);
        result+=diffuse*focus*railLight.x/(.038+dot(d,d)*5.);
    }
    return result;
}
vec4 acrylic(vec3 sceneColor,vec3 specular,vec3 N,vec3 V,float code,float alpha){
    vec2 uv=gl_FragCoord.xy/viewport;
    vec4 P=vec4(world,1.);
    vec3 local=(standFrame*P).xyz;
    float graze=pow(1.-clamp(abs(dot(N,V)),0.,1.),4.);
    float nextD;
    int side;
    float d=nearestWall(P,side,nextD);
    bool top=code==3.;
    bool clear=code==4.;
    vec3 behindGlass=pow(textureLod(behind,uv,top?3.5:clear?.05:2.55).rgb,vec3(2.2));
    vec3 reflection=vec3(0.);
    vec3 base=sceneColor*tint.rgb;
    float rail=railIrradiance(N);
    if(top){
        vec4 r=textureLod(mirrorTex,uv,baseStyle.z);
        vec3 reflected=pow(r.rgb,vec3(2.2));
        float mixAmount=clamp(baseStyle.y*(.43+.64*graze)*r.w,0.,.77);
        float materialAO=1.-occlusion.x*rectangularOcclusion();
        float nearBoundary=1.-occlusion.z*exp(-d/.031);
        base=base*materialAO*nearBoundary+vec3(.72,.89,1.)*rail*.09;
        // Transmission of the aluminium extrusion directly below the milky plate.
        float middle=1.-smoothstep(.043,.056,abs(local.x));
        float transmission=clamp(1.-baseStyle.x+middle*through.x,0.,.94);
        vec3 railBase=pow(textureLod(behind,uv,through.y).rgb,vec3(2.2));
        base=mix(mix(behindGlass,railBase,middle),base,1.-transmission);
        base*=1.-through.z*exp(-abs(local.x)/.126);
        base*=1.-through.w*exp(-abs(local.y-.274)/.014);
        base=mix(base,reflected*materialAO,mixAmount);
        vec3 h=specular*baseStyle.w;
        base+=h*(.58+.42*materialAO);
        alpha=.985;
    }else{
        float mask=step(.93,abs(dot(bounds[side].xyz,N)));
        vec4 r=readMirror(side,uv,clear?.10:wallStyle.z);
        float gain=wallStyle.y+wallStyle.w*graze;
        vec3 R=pow(r.rgb,vec3(2.2));
        float h=abs(local.z);
        float surround=1.-occlusion.w*(exp(-h/.024)+.49*exp(-nextD/.044));
        vec3 ray=specular*mix(1.,trimTone.z,mask);
        if(clear){
            float q=clamp(alpha+graze*.18+min(1.,max(max(ray.r,ray.g),ray.b))*.73+gain*mask*r.a,.029,.97);
            base=(alpha*base+gain*r.a*R*mask+ray+rail*.022)/q;
            alpha=q;
        }else{
            float f=clamp(wallStyle.x*(side<2?trimTone.w:1.),.04,1.);
            base=mix(behindGlass,base,f)*surround;
            base+=vec3(.86,.95,1.)*rail*.35;
            float amount=clamp(mask*gain*r.a,0.,.69);
            base=mix(base,R,amount)+ray;
            alpha=.86;
        }
    }
    return vec4(base,alpha);
}
vec3 coating(vec3 result,vec3 c,float code,vec3 H,vec3 N,vec3 V,float shine){
    float edge=pow(1.-clamp(abs(dot(N,V)),0.,1.),4.);
    vec3 sky=mix(vec3(.029,.033,.040),vec3(.69,.73,.81),smoothstep(-.15,.85,H.z));
    float lobe=0.;
    for(int j=0;j<4;j++){
        vec3 d=normalize(lamp[j]-world);
        lobe+=exp(-max(0.,1.-dot(H,d))/.0077);
    }
    if(code==7.){
        float wood=step(.08,c.r);
        result=mix(result,result*vec3(1.,.992,.98),.50);
        result*=mix(trimTone.x,trimTone.y,wood);
        result+=(lobe*(.12+.10*shine)+sky*(.011+.11*edge))*finish.z;
    }else if(code==8.){
        result=mix(result,c*sky*1.35,finish.x)+finish.y*lobe*.37;
    }else if(code==9.){
        result*=vec3(1.05,1.,.89)*tint.w;
    }else if(code==10.||code==11.){
        result+=finish.w*(sky*.15+edge+lobe*2.);
    }else{
        result+=.028*(sky*edge*1.5+.25*lobe);
    }
    return result;
}
