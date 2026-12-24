"""Benchmark one four-camera host RGB observation, with and without Sorbonne camera response."""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("scene", type=Path)
parser.add_argument("project", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--placement", type=Path)
parser.add_argument("--no-viewport", action="store_true")
parser.add_argument("--single", action="store_true")
parser.add_argument("--fps", type=int, default=15)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--splats",type=int,choices=(0,1),required=True)
parser.add_argument("--lighting",choices=("full","direct"),required=True)
parser.add_argument("--physics",type=int,choices=(0,1),required=True)
parser.add_argument("--move",action="store_true")
args = parser.parse_args()
args.output.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(args.project))
from isaacsim import SimulationApp

startup = time.perf_counter()
app = SimulationApp({"headless": True, "multi_gpu": False, "renderer": "RealTimePathTracing",
                     "disable_viewport_updates":args.no_viewport, "enable_crashreporter": False})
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
    if args.placement:
        from pxr import Sdf, Usd, UsdGeom
        placement = Usd.Stage.Open(str(args.placement))
        stage.SetEditTarget(stage.GetSessionLayer())
        stage.GetPrimAtPath("/World/Task/Pawn").SetActive(False)
        stage.GetPrimAtPath("/World/Task/Board").SetActive(False)
        source_root = placement.GetDefaultPrim()
        roots = [source_root] if source_root else list(placement.GetPseudoRoot().GetChildren())
        pieces_count = 0
        for root in roots:
            target = stage.DefinePrim("/World/RecordedSet/" + root.GetName())
            target.GetReferences().AddReference(str(args.placement), root.GetPath())
            for prim in list(Usd.PrimRange(target)):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                parts = str(prim.GetPath()).split("/")
                is_piece = any(s.startswith("Piece_") for s in parts)
                if is_piece or any(s.startswith("Chessboard") for s in parts):
                    UsdPhysics.CollisionAPI.Apply(prim)
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                if is_piece:
                    UsdPhysics.RigidBodyAPI.Apply(prim)
                    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.035)
                    pieces_count += 1
        assert pieces_count == 32, pieces_count
        print("RECORDED_SET",pieces_count,flush=True)
    settings=carb.settings.get_settings()
    backdrop=stage.GetPrimAtPath('/World/RoomResidual')
    assert backdrop
    splat_prims=[(str(p.GetPath()),str(p.GetTypeName())) for p in Usd.PrimRange(backdrop)]
    backdrop.SetActive(bool(args.splats))
    rt_keys=['/rtx/indirectDiffuse/enabled','/rtx/rtpt/maxBounces','/rtx/rtpt/maxSpecularAndTransmissionBounces']
    for k in rt_keys[1:]: settings.set_int(k,10)
    defaults={k:settings.get(k) for k in rt_keys}
    if args.lighting=='direct':
        settings.set_bool(rt_keys[0],False)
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
    for _ in range(16): images,_=observe()
    assert images
    from raster import Raster
    # In the manual physics loop USD carries the current body poses into OpenGL.
    settings.set_bool('/physics/updateToUsd',True)
    solver=omni.physx.get_physx_simulation_interface()
    interface=omni.physx.get_physx_interface()
    renderer=Raster(stage,rig,args.splats)
    sim_clock=timeline.get_current_time()
    def raster_observe():
        global sim_clock
        start=now()
        if args.physics:
            for tick in range(16):
                solver.simulate(1/240,sim_clock+tick/240)
                solver.fetch_results()
            interface.update_transformations(False,True,True)
        physics_done=now()
        sim_clock+=1/args.fps
        yaw=np.deg2rad(3.)*np.sin(sim_clock*2*np.pi/3) if args.move else 0.
        images=renderer.observe(response,camera_yaw=yaw)
        return images,[physics_done-start,now()-physics_done]
    for _ in range(4): images,_=raster_observe()
    for name,img in images.items():
        assert img.std()>3,name
        Image.fromarray(img).save(args.output/(name+'.png'))
    blocks=[]
    for block in range(args.repeats):
        start_sim=sim_clock
        start=now()
        parts=[raster_observe()[1] for _ in range(args.fps)]
        wall=now()-start
        blocks.append(dict(wall_s=wall,sim_s=sim_clock-start_sim,steps=16*args.fps*args.physics,parts=parts))
        print('BLOCK',wall,flush=True)
    report=dict(splats=args.splats,physics=args.physics,lighting='raster',fps=args.fps,
                resolution={k:v['size'] for k,v in rig['cameras'].items()},blocks=blocks,
                renderer=renderer.ctx.info['GL_RENDERER'],moving_cameras=args.move,mesh_count=len(renderer.objects),
                splat_count=len(renderer.xyz) if args.splats else 0)
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2))
    exit_code=0
except BaseException:
    traceback.print_exc()
finally:
    print('BENCH_EXIT',exit_code,flush=True)
    app.close(wait_for_replicator=False,exit_code=exit_code)
