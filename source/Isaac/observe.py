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
    for _ in range(12): images,_=observe()
    assert images
    if not args.physics:
        settings.set_bool("/app/player/playSimulations",False)
    for _ in range(4): images,_=observe()
    assert images
    for name,img in images.items():
        Image.fromarray(img).save(args.output/(name+'.png'))
    import omni.kit.app
    ticks=[0]
    def count_kit(event):
        ticks[0]+=1
    sub=omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(count_kit)
    blocks=[]
    for block in range(args.repeats):
        ticks0=ticks[0]
        count=physics[0]
        sim=timeline.get_current_time()
        start=now()
        parts=[observe()[1] for _ in range(args.fps)]
        wall=now()-start
        elapsed=timeline.get_current_time()-sim
        steps=physics[0]-count
        print('BLOCK',wall,elapsed,steps,'kit',ticks[0]-ticks0,flush=True)
        assert abs(elapsed-1)<.001 and steps==240*args.physics,(elapsed,steps)
        blocks.append(dict(wall_s=wall,sim_s=elapsed,steps=steps,kit=ticks[0]-ticks0,parts=parts))
    report=dict(splats=args.splats,physics=args.physics,lighting=args.lighting,fps=args.fps,
                resolution={k:v['size'] for k,v in rig['cameras'].items()},blocks=blocks,
                renderer='RealTimePathTracing',settings={k:settings.get(k) for k in rt_keys},defaults=defaults,backdrop=splat_prims)
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2))
    exit_code=0
except BaseException:
    traceback.print_exc()
finally:
    print('BENCH_EXIT',exit_code,flush=True)
    app.close(wait_for_replicator=False,exit_code=exit_code)
