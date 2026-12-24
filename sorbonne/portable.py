"""Independent check of the exported XML/USD. No scene construction in this module."""

from .model import *
from PIL import Image
import time, os


def save(p, a):
    assert a.dtype == np.uint8 and np.std(a) > 9.0 and 12 < a.mean() < 242
    Image.fromarray(a[:, :, :3]).save(p)
    return dict(mean=float(a.mean()), std=float(a.std()), w=a.shape[1], h=a.shape[0])


def check(kind, states, contacts, steps):
    assert all(np.isfinite(v).all() for v in states.values())
    if steps < 240:
        return
    if kind == "drop":
        assert set(states) == {"block", "ball"} and contacts > 0
        for p in states.values():
            z = (p[:3, 3] - TABLE["center"]) @ np.array(TABLE["Q"])[:, 2]
            assert 0.019 < z < 0.021, p
    if kind.startswith("chess"):
        assert len(states) == 32 and contacts >= 32
        assert min(t[2, 2] for t in states.values()) > 0.995
        for name, s in objects(Config(chess=True), {}).items():
            if s["kind"] == "piece":
                assert np.linalg.norm(s["pose"][:3, 3] - states[name][:3, 3]) < 0.003


def run_mj(file, dest, steps, photos=True):
    from .mj import mj

    m = mj.MjModel.from_xml_path(str(file))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    mj.mj_step(m, d, nstep=steps)
    mj.mj_forward(m, d)
    assert abs(d.time - steps / 240) < 1.0e-7
    states = {}
    for i in range(m.njnt):
        if m.jnt_type[i] != mj.mjtJoint.mjJNT_FREE:
            continue
        j = m.jnt_bodyid[i]
        T = I.copy()
        T[:3, 3] = d.xpos[j]
        T[:3, :3] = d.xmat[j].reshape((3, 3))
        states[m.body(j).name] = T
    check(Path(file).stem, states, d.ncon, steps)
    result = dict(
        steps=steps,
        time=float(d.time),
        contacts=d.ncon,
        states={k: v.tolist() for k, v in states.items()},
        images={},
    )
    if photos:
        gl = mj.GLContext(1920, 1080)
        gl.make_current()
        cx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100)
        from OpenGL import GL

        GL.glLightModeli(GL.GL_LIGHT_MODEL_LOCAL_VIEWER, GL.GL_TRUE)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, cx)
        scene = mj.MjvScene(m, maxgeom=2000)
        cam = mj.MjvCamera()
        opt = mj.MjvOption()
        try:
            for k in CAMERAS:
                cam.type = mj.mjtCamera.mjCAMERA_FIXED
                cam.fixedcamid = m.camera(k).id
                mj.mjv_updateScene(m, d, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
                w, h = map(int, m.cam_resolution[cam.fixedcamid])
                rect = mj.MjrRect(0, 0, w, h)
                mj.mjr_render(rect, scene, cx)
                buf = np.empty((h, w, 3), np.uint8)
                mj.mjr_readPixels(buf, None, rect, cx)
                result["images"][k] = save(Path(dest) / (k + ".png"), buf[::-1])
        finally:
            cx.free()
            gl.free()
    return result


def run_px(app, file, dest, steps, photos=True):
    from pxr import Usd, UsdGeom, UsdUtils, UsdPhysics, Gf
    import omni.usd, omni.physx, carb
    import omni.replicator.core as rep

    ctx = omni.usd.get_context()
    assert ctx.open_stage(str(file))
    while ctx.get_stage_loading_status()[2]:
        app.update()
    u = ctx.get_stage()
    u.SetEditTarget(u.GetSessionLayer())
    spec = json.loads(u.GetRootLayer().customLayerData["sorbonne"])
    s = carb.settings.get_settings()
    s.set_bool("/app/player/playSimulations", False)
    s.set_float("/rtx/post/tonemap/filmIso", float(spec["lighting"]["iso"]))
    s.set_bool("/rtx/rtpt/gaussian/skipTonemapping/enabled", False)
    for k in ("maxBounces", "maxSpecularAndTransmissionBounces"):
        s.set_int("/rtx/rtpt/" + k, int(spec["lighting"][k]))
    s.set_bool("/rtx/indirectDiffuse/enabled", True)
    sim = omni.physx.get_physx_simulation_interface()
    api = omni.physx.get_physx_interface()
    cache = UsdUtils.StageCache.Get()
    id = cache.GetId(u)
    if not id.IsValid():
        id = cache.Insert(u)
    counts = [0, 0.0]

    def add(dt):
        counts[0] += 1
        counts[1] += dt

    cb = api.subscribe_physics_step_events(add)
    assert sim.attach_stage(id.ToLongInt())
    try:
        dt = 1.0 / 240
        for j in range(steps):
            sim.simulate(dt, j * dt)
            sim.fetch_results()
        api.update_transformations(False, True, True, False)
        states = {}
        root = u.GetPrimAtPath("/World/Props")
        if root:
            for p in root.GetChildren():
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    states[p.GetName()] = np.array(
                        UsdGeom.Xformable(p).GetLocalTransformation()
                    ).T.copy()
        contacts = len(sim.get_contact_report()[1]) if states else 0
        check(Path(file).stem, states, contacts, steps)
        assert counts[0] == steps, counts
    finally:
        sim.detach_stage()
        cb = None
    result = dict(
        steps=steps,
        time=counts[1],
        contacts=contacts,
        states={k: v.tolist() for k, v in states.items()},
        images={},
    )
    if photos:
        # Keep the final native pose after detachment, independent of authoring defaults.
        for key, T in states.items():
            f = UsdGeom.Xformable(u.GetPrimAtPath("/World/Props/" + key))
            f.ClearXformOpOrder()
            f.MakeMatrixXform().Set(Gf.Matrix4d(*T.T.ravel().tolist()))
        prod = {}
        ann = {}
        for k, path in spec["cameras"].items():
            prod[k] = rep.create.render_product(path, tuple(RIG[k]["size"]))
            ann[k] = rep.AnnotatorRegistry.get_annotator("rgb")
            ann[k].attach([prod[k]])
        for _ in range(14):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        for k, a in ann.items():
            im = a.get_data(do_array_copy=True)[:, :, :3]
            assert tuple(RIG[k]["size"]) == im.shape[1::-1]
            result["images"][k] = save(Path(dest) / (k + ".png"), im)
            a.detach([prod[k]])
            prod[k].destroy()
    ctx.close_stage()
    app.update()
    return result
