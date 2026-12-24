"""Benchmark one four-camera host RGB observation, with and without Sorbonne camera response."""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--scene", type=Path, default=Path(__file__).with_name("PhysicalChess.usdc"))
parser.add_argument("--output", type=Path, default=Path("observation"))
parser.add_argument("--single", action="store_true")
parser.add_argument("--fps", type=int, default=15)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--splats",type=int,choices=(0,1),default=1)
parser.add_argument("--lighting",choices=("full","direct","short"),default="full")
parser.add_argument("--physics",type=int,choices=(0,1),default=1)
args = parser.parse_args()
args.output.mkdir(exist_ok=True, parents=True)

from isaacsim import SimulationApp

startup = time.perf_counter()
app = SimulationApp({"headless": True, "multi_gpu": False, "renderer": "RealTimePathTracing",
                     "disable_viewport_updates":True, "enable_crashreporter": False})
exit_code = 1
try:
    import carb
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    import omni.timeline
    import omni.physx
    from PIL import Image
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema

    carb.settings.get_settings().set_bool("/rtx/rtpt/gaussian/skipTonemapping/enabled", False)
    ctx = omni.usd.get_context()
    assert ctx.open_stage(str(args.scene))
    while ctx.get_stage_loading_status()[2]:
        app.update()
    stage = ctx.get_stage()
    settings=carb.settings.get_settings()
    backdrop=stage.GetPrimAtPath('/World/RoomResidual')
    assert backdrop
    splat_prims=[(str(p.GetPath()),str(p.GetTypeName())) for p in Usd.PrimRange(backdrop)]
    backdrop.SetActive(bool(args.splats))
    rt_keys=['/rtx/indirectDiffuse/enabled','/rtx/rtpt/maxBounces','/rtx/rtpt/maxSpecularAndTransmissionBounces']
    for k in rt_keys[1:]: settings.set_int(k,10)
    defaults={k:settings.get(k) for k in rt_keys}
    if args.lighting in ('short','direct'):
        settings.set_bool(rt_keys[0],args.lighting=='short')
        for k in rt_keys[1:]: settings.set_int(k,1)
    print('CONFIG', defaults, splat_prims[:12],flush=True)
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            PhysxSchema.PhysxSceneAPI.Apply(prim).CreateTimeStepsPerSecondAttr(240)
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_time_codes_per_second(args.fps)
    rig = json.loads((args.scene.parent / "cameras.json").read_text())
    products, rgb, masks = {}, {}, {}
    for name, path in rig["paths"].items():
        if args.single and name != "wrist":
            continue
        products[name] = rep.create.render_product(path, tuple(rig["cameras"][name]["size"]))
        rgb[name] = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb[name].attach([products[name]])
    physics = [0, 0.]
    def count_step(dt):
        physics[0] += 1
        physics[1] += dt
    subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(count_step)
    from response import CameraResponse
    from time import perf_counter as now

    response={name:CameraResponse(name) for name in rgb}
    for name,product in products.items():
        masks[name]=rep.AnnotatorRegistry.get_annotator('instance_id_segmentation',init_params={'colorize':False})
        masks[name].attach([product])

    def observe():
        start=now()
        rep.orchestrator.step(rt_subframes=1,delta_time=1/args.fps,pause_timeline=False)
        rendered=now()
        images={}
        for name in rgb:
            pixels=rgb[name].get_data(do_array_copy=True)
            seg=masks[name].get_data(do_array_copy=True)
            if np.size(seg['data'])==0 or pixels.size==0:
                return None,None
            images[name]=response[name](pixels,seg)
            w,h=rig['cameras'][name]['size']
            assert images[name].shape==(h,w,3)
        return images, [rendered-start,now()-rendered]

    settings.set_int('/persistent/simulation/minFrameRate',args.fps)
    timeline.play()
    from pxr import Sdf, UsdShade
    shaders = [UsdShade.Shader(p) for p in stage.Traverse() if p.GetTypeName() == 'Shader']
    image = next(sh for sh in shaders if sh.GetInput('file') and 'Veneer' in str(sh.GetInput('file').Get()))
    print('TEXTURE',image.GetPath(),flush=True)
    for sh in shaders:
        if sh.GetPath().GetParentPath() == image.GetPath().GetParentPath():
            print('SHADER',sh.GetPath(),[(i.GetBaseName(),str(i.Get())[:80]) for i in sh.GetInputs()],flush=True)
    orig = np.array(Image.open(str(image.GetInput('file').Get().resolvedPath)).convert('RGB'))
    print('ALBEDO',np.percentile(orig[::8,::8], [5,50,95],axis=(0,1)),flush=True)
    # Masks follow the same physical UV layout used to generate the veneer.
    h,w=orig.shape[:2]
    yy,xx=np.ogrid[:h,:w]
    ix=np.floor(((xx+.5)/4-216.25)/44.23+4)
    iy=np.floor(((yy+.5)/4-210)/44.54+4)
    inside=(ix>=0)&(ix<8)&(iy>=0)&(iy<8)
    dark=inside & ((ix+iy)%2==1)
    group=np.where(dark,0,np.where(inside,1,2))
    shader=next(sh for sh in shaders if sh.GetPath()==image.GetPath().GetParentPath().AppendChild('Principled_BSDF'))
    variants={'satin':(.34,.035,1.42,[.88,.97,1.05],[.91,.88,.84],[.83,.64,.41]),
              'lowcoat':(.32,0.,1.30,[1,1,1],[.94,.92,.89],[.80,.61,.41]),
              'walnut':(.27,.08,1.45,[.78,.88,1.03],[1,.98,.91],[.82,.64,.42])}
    from pxr import Sdf
    for name,(rough,coat,ior,darkgain,lightgain,bordergain) in variants.items():
        shader.GetInput('roughness').Set(rough)
        shader.GetInput('clearcoat').Set(coat)
        shader.GetInput('ior').Set(ior)
        gains=[darkgain,lightgain,bordergain]
        dest=args.output/name;dest.mkdir(exist_ok=True)
        if gains:
            tex=args.output.parent/(name+'.png')
            Image.fromarray(np.uint8(np.clip(orig.astype('f')*np.asarray(gains,dtype='f')[group]+.5,0,255))).save(tex)
            image.GetInput('file').Set(Sdf.AssetPath(str(tex)))
        for _ in range(26): images,_=observe()
        for cam,reader in rgb.items():
            raw=reader.get_data(do_array_copy=True)
            result=response[cam]
            prior=result.lut
            result.lut=np.tile(np.arange(256,dtype='u1')[:,None],(1,3))
            und=result(raw,None)
            result.lut=prior
            Image.fromarray(und).save(dest/(cam+'.jpg'),quality=98,subsampling=0)
        print('DONE', name, flush=True)
    exit_code=0
except BaseException:
    traceback.print_exc()
finally:
    print('BENCH_EXIT',exit_code,flush=True)
    app.close(wait_for_replicator=False,exit_code=exit_code)
