"""Adapt the external renderers to the OmniPBR subset constants, independently of physics."""
from pathlib import Path
import shutil, sys
D=Path(sys.argv[1]).resolve()
assert (D/'BUILDING').exists()
def patch(file,old,new):
    f=D/file
    text=f.read_text()
    if new in text:return
    assert text.count(old)==1, (file,old)
    f.write_text(text.replace(old,new))
patch('tools/usd_scene.py','val.path != "OmniSurface.mdl"','val.path not in ("OmniSurface.mdl", "OmniPBR.mdl")')
patch('sorbonne/gl.py','    elif m == "board":','''    elif m.startswith("NVIDIA_"):
        # The arm is opaque. Keep the two PBR scalars in the per-face attributes.
        return (16.0 + float(r["metal"]), 1.0, float(r["rough"])), diff
    elif m == "board":''')
patch('sorbonne/mesh.frag','    if(board||table||glass){','''    if(code>=16.){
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
    }else if(board||table||glass){''')
patch('sorbonne/native.py','        if name == "Acrylic_base":\n            params.update','''        if name.startswith("NVIDIA_"):
            # Classic MuJoCo uses Phong. Store PBR values as well for modern viewers.
            metal, rough = float(r["metal"]), float(r["rough"])
            params.update(metallic=str(metal), roughness=str(rough),
                          specular=str(.04*(1.-metal)+metal*float(np.mean(col))),
                          shininess=str(min(1., (2./max(rough, .08)**4 - 2.) / 128.)))
        if name == "Acrylic_base":
            params.update''')
patch('sorbonne/cycles.py','                self.call(\n                    "details",','''                arm = [r for r in records(cfg, {}) if r["material"].startswith("NVIDIA_")]
                assert len(arm) == 24
                for r in arm:
                    self.call("arm", r["owner"], r["material"], r["diffuse"],
                              r["rough"], r["metal"], r["data"].tobytes())
                self.call(
                    "details",''')
patch('sorbonne/cycles_worker.py','            key = arm.get(stem)','''            if stem in arm:
                o.hide_render = True
                continue
            key = arm.get(stem)''')
patch('sorbonne/cycles_worker.py','    def details(self, d):','''    def arm(self, k, name, rgb, rough, metallic, buf):
        a = np.frombuffer(buf,np.float32).reshape(-1,8)
        o = self.geometry(k+"_"+name, a)
        mesh = o.data
        mesh.polygons.foreach_set("use_smooth",np.ones(len(mesh.polygons),dtype=bool))
        mesh.normals_split_custom_set_from_vertices(a[:,3:6].copy())
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            bsdf = next(n for n in mat.node_tree.nodes if n.type=="BSDF_PRINCIPLED")
            bsdf.inputs["Base Color"].default_value = (*rgb,1.)
            bsdf.inputs["Metallic"].default_value = metallic
            bsdf.inputs["Roughness"].default_value = rough
        mesh.materials.append(mat)
        self.fixed.append((o,k,Matrix.Identity(4)))
        return True

    def details(self, d):''')
shutil.copyfile(Path(__file__),D/'code'/Path(__file__).name)
print('Adapted',D)
