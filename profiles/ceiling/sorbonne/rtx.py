"""Isaac Sim RTX render products. The scene is a read-only source with session edits."""

import time, os
from .model import *
from .physx import xf
from pxr import Usd, UsdGeom, UsdLux, Gf, UsdShade, Sdf, UsdPhysics
import omni.usd, omni.replicator.core as rep, carb
from PIL import Image

flip = np.diag([1.0, -1.0, -1.0, 1.0])


def transform(p):
    z = UsdGeom.Xformable(p)
    z.ClearXformOpOrder()
    return z.MakeMatrixXform()


def world(p):
    return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(p)).T.copy()


def attr(p, n, v):
    a = p.GetAttribute(n)
    if a:
        a.Set(v)


class RTX:
    def __init__(self, app, cfg, specs, quality="rtx", led=False, rig=None):
        self.app = app
        self.cfg = cfg
        self.quality = quality
        self.led = led
        self.specs = specs
        self.rig = rig or RIG
        ctx = omni.usd.get_context()
        assert ctx.open_stage(str(USD / "PhysicalChess.usdc"))
        while ctx.get_stage_loading_status()[2]:
            app.update()
        self.stage = u = ctx.get_stage()
        u.SetEditTarget(u.GetSessionLayer())
        self.settings = st = carb.settings.get_settings()
        st.set_bool("/app/player/playSimulations", False)
        st.set_bool("/rtx/rtpt/gaussian/skipTonemapping/enabled", False)
        st.set_bool("/rtx/post/motionblur/enabled", False)
        from .usd_assets import configure_room, room_params, heads

        heads(u)
        from .shields import setup_uv

        setup_uv(u)
        self.splats = configure_room(u, quality)
        n = room_params(quality).get("bounces", 4 if quality in ("rtx-low", "rtx-live") else 10)
        if quality in ("rtx-sync", "rtx-speed"):
            n = 5
        self.bounces(n, 3 if quality == "rtx-speed" else n, True)
        self.sensor = None
        self.subframes = {"rtx-still": 8, "rtx": 3, "rtx-room": 2, "rtx-low": 1, "rtx-single": 1}.get(
            quality, 2
        )
        self.mesh_ops = {}
        self.capture_ops = {}
        self.products = {}
        self.rgb = {}
        self.initial = {}
        div = 2 if quality in ("rtx-low", "rtx-live") else 1
        self.sizes = {k: tuple(v // div for v in self.rig[k]["size"]) for k in cfg.cameras}
        # No timeline-driven contacts or simulation callbacks in this render copy.
        u.GetPrimAtPath("/World/Physics").SetActive(False)
        u.GetPrimAtPath("/World/UR10e/Joints").SetActive(False)
        self.glass = []
        self.lights = []
        for p in list(u.Traverse()):
            if p.IsA(UsdLux.RectLight) or p.IsA(UsdLux.DomeLight):
                self.lights.append(p)
            if p.GetName() == "Optics":
                self.glass.append(p)
        if cfg.robot:
            ref = last(fk(Q0, 0))
            for k, t in ref.items():
                p = u.GetPrimAtPath("/World/UR10e/" + k)
                if p and p.IsA(UsdGeom.Xform):
                    self.initial[k] = (
                        I  # normalized robot links, not the pose embedded in the reference
                    )
                    self.mesh_ops[k] = transform(p)
            from .usd_assets import harness

            harness(u, "/World/UR10e")
        else:
            u.GetPrimAtPath("/World/UR10e").SetActive(False)
        # Reuse the untouched source hierarchy as an invisible library. Copy only
        # requested visual roots into the session so their transforms follow physics.
        self.extra = []
        anchors = objects(Config(chess=True), {})
        recorded = u.GetPrimAtPath("/World/RecordedSet")
        UsdGeom.Imageable(recorded).CreateVisibilityAttr().Set("invisible")
        source = list(recorded.GetChildren())
        UsdGeom.Xform.Define(u, "/World/Objects")

        def clone(p, k, name, anchor):
            path = Sdf.Path("/World/Objects/" + name)
            local = np.linalg.inv(anchors[anchor]["pose"]) @ world(p)
            assert Sdf.CopySpec(u.GetRootLayer(), p.GetPath(), u.GetSessionLayer(), path)
            prim = u.GetPrimAtPath(path)
            UsdGeom.Imageable(prim).CreateVisibilityAttr().Set("inherited")
            self.extra.append((k, transform(prim), local))

        if cfg.chess:
            for p in source:
                name = p.GetName()
                if name.startswith("Piece_") or not p.IsA(UsdGeom.Xform):
                    continue
                if name.startswith("Chessboard"):
                    clone(p, "board", "ch_" + name, "board")
            from .usd_assets import clock_geometry

            dial = clock_geometry(u, "/World/Objects/Dial", specs["clock"]["raised"])
            self.extra.append(("clock", transform(dial), I))
        for k, s in specs.items():
            if s.get("builtin"):
                continue
            base = "/World/Objects/obj_" + k
            if s["kind"] == "piece":
                p = next(
                    x
                    for x in source
                    if x.GetName().startswith("Piece_") and x.GetName().split("_")[-1] == s["symbol"]
                )
                clone(p, k, "obj_" + k, "piece_" + p.GetName().split("_")[1])
                continue
            if s["kind"] == "sphere":
                z = UsdGeom.Sphere.Define(u, base)
                z.CreateRadiusAttr(s["size"])
            else:
                z = UsdGeom.Cube.Define(u, base)
                z.CreateSizeAttr(1.0)
            z.CreateDisplayColorAttr([Gf.Vec3f(*s.get("color", [0.6, 0.21, 0.03]))])
            self.mesh_ops[k] = transform(z.GetPrim())
            self.initial[k] = np.diag([*s["size"], 1.0]) if s["kind"] == "box" else I
        self.lamp_ops = []
        for i in range(3):
            z = UsdLux.RectLight.Define(u, f"/World/LED/Strip{i}")
            z.CreateWidthAttr(1.42 if i == 0 else 1.24)
            z.CreateHeightAttr(0.014)
            z.CreateColorAttr(Gf.Vec3f(0.9, 0.96, 1.0))
            z.CreateIntensityAttr(0.0)
            pose = mat(
                [-0.008, -1.117, 1.114] if i == 0 else [(-0.704 if i == 1 else 0.696), -1.11, 0.493]
            )
            if i:
                pose[:3, :3] = np.column_stack(
                    ([0, 0, 1], [0, 1 if i == 1 else -1, 0], [-1 if i == 1 else 1, 0, 0])
                )
            z.AddTransformOp().Set(xf(pose))
            self.lamp_ops.append(z)
        self.switch(led)
        for k in cfg.cameras:
            cam = UsdGeom.Camera.Define(u, "/World/Rig/" + k)
            self.capture_ops[k] = cam.AddTransformOp()
            self.optics(k, self.rig[k])
            prod = rep.create.render_product(str(cam.GetPath()), self.sizes[k])
            self.products[k] = prod
            annot = rep.AnnotatorRegistry.get_annotator(
                "rgb", device="cuda:0" if quality in CUDA_MODES else "cpu"
            )
            annot.attach([prod])
            self.rgb[k] = annot
        self.warm = False
        self.bindings = None

    def optics(self, k, rig):
        c = UsdGeom.Camera(self.stage.GetPrimAtPath("/World/Rig/" + k))
        K = np.array(rig["K"])
        w, h = rig["size"]
        f = 18.0
        c.CreateFocalLengthAttr(f)
        c.CreateHorizontalApertureAttr(f * w / K[0, 0])
        c.CreateVerticalApertureAttr(f * h / K[1, 1])
        c.CreateHorizontalApertureOffsetAttr(f * (w * 0.5 - 0.5 - K[0, 2]) / K[0, 0])
        c.CreateVerticalApertureOffsetAttr(f * (K[1, 2] + 0.5 - h * 0.5) / K[1, 1])
        c.CreateClippingRangeAttr(Gf.Vec2f(float(rig["near"]), 1000.0))

    def bounces(self, total, spec, indirect):
        s = self.settings
        s.set_bool("/rtx/indirectDiffuse/enabled", indirect)
        s.set_int("/rtx/rtpt/maxBounces", total)
        s.set_int("/rtx/rtpt/maxSpecularAndTransmissionBounces", spec)

    def layer(self, clear, frost):
        for p in self.stage.GetPrimAtPath("/World/PhysicalStand").GetChildren():
            if p.GetName().startswith("Clear_span_robot"):
                show = clear
            elif p.GetName().startswith("guard_robot_panel"):
                show = frost
            else:
                continue
            UsdGeom.Imageable(p).CreateVisibilityAttr().Set("inherited" if show else "invisible")
        return True

    def ceiling(self, f):
        # Reuse the original RectLight nodes, instantiate additional measured panels as needed.
        n = len(f['lights'])
        for i in range(6,n+1):
            path = '/World/PhysicalStand/Ceiling_fit_'+str(i)
            if not self.stage.GetPrimAtPath(path):
                root = UsdGeom.Xform.Define(self.stage,path)
                root.AddTranslateOp()
                z = UsdLux.RectLight.Define(self.stage,path+'/Ceiling_fit_'+str(i))
                z.CreateNormalizeAttr(True)
                z.CreateColorAttr(Gf.Vec3f(1.,.965,.91))
        for i in range(n+1,getattr(self,'n_ceiling',5)+1):
            name = '/Ceiling_fit_'+str(i)
            prim=self.stage.GetPrimAtPath('/World/PhysicalStand'+name+name)
            if prim:UsdLux.RectLight(prim).GetIntensityAttr().Set(0.)
        self.n_ceiling=max(n,getattr(self,'n_ceiling',5))
    def emitter_list(self):
        ans=[]
        for p in self.stage.Traverse():
            if p.IsA(UsdLux.RectLight):
                z=UsdLux.RectLight(p)
                ans.append([str(p.GetPath()),world(p).tolist(),z.GetWidthAttr().Get(),z.GetHeightAttr().Get(),z.GetIntensityAttr().Get(),z.GetNormalizeAttr().Get(),list(z.GetColorAttr().Get())])
        return ans


    def switch(self, led, parameters=None):
        from .light import light, configure

        f = parameters or light()
        if parameters is None and (ROOT/'ceiling.json').is_file() and not led:
            f.update(read(ROOT/'ceiling.json'))
        self.ceiling(f)
        configure(self.stage, f, led, self.lamp_ops)
        self.settings.set_float("/rtx/post/tonemap/filmIso", float(f["iso"]))
        self.led = led

    def configure(self, p, led, steps=4):
        self.switch(led, p)
        for _ in range(steps):
            self.draw(1)
        return {k: v.get_data(do_array_copy=True)[:, :, :3] for k, v in self.rgb.items()}

    def move(self, links, cams, objects):
        # The renderer owns the session layer. Send one USD notice for the whole
        # pose, with no simulation or stage reads inside the change block.
        count = len(self.mesh_ops) + len(self.extra) + len(self.capture_ops)
        if self.bindings is None or count != len(self.bindings):
            layer = self.stage.GetSessionLayer()
            entries = [(k, op, self.initial[k]) for k, op in self.mesh_ops.items()]
            entries += list(self.extra) + [(k, op, flip) for k, op in self.capture_ops.items()]
            self.bindings = []
            for k, op, local in entries:
                op.Set(xf(I))
                writer = layer.GetAttributeAtPath(op.GetAttr().GetPath())
                if not writer:
                    raise RuntimeError("No session transform for " + str(op))
                self.bindings.append((k, writer, local))
            self.previous = [None] * count
        poses = {k: o["pose"] for k, o in objects.items()}
        poses.update(links)
        noncams = count - len(self.capture_ops)
        changes = []
        for i, (k, writer, local) in enumerate(self.bindings):
            t = poses[k] if i < noncams else cams[k]
            key = t.tobytes()
            if key != self.previous[i]:
                changes.append((i, writer, key, xf(t @ local)))
        if changes:
            with Sdf.ChangeBlock():
                for i, writer, key, value in changes:
                    writer.default = value
                    self.previous[i] = key

    def draw(self, n):
        rep.orchestrator.step(rt_subframes=n, delta_time=0.0, pause_timeline=True)

    def calibration(self, params, buf=None):
        from .cuda_sensor import CameraSet

        self.sensor = CameraSet(params, self.sizes, buf)

    def pinholes(self):
        return self.sensor.raw(), {}

    def capture(self, links, cams, objects):
        t = time.perf_counter()
        self.move(links, cams, objects)
        if not self.warm:
            for _ in range(14):
                self.draw(1)
            self.warm = True
        a = time.perf_counter()
        if self.quality in LOW_LATENCY:
            self.draw(1)
        else:
            self.draw(1)
            self.draw(self.subframes)
        b = time.perf_counter()
        if self.sensor is not None:
            images, stats = self.sensor.resolve(self.rgb)
            return images, dict(stats, update=a - t, render=b - a)
        result = {k: v.get_data(do_array_copy=True) for k, v in self.rgb.items()}
        for k, v in result.items():
            assert v.shape == (*self.sizes[k][::-1], 4), (k, v.shape)
        c = time.perf_counter()
        return result, dict(update=a - t, render=b - a, read=c - b)

    def folded(self, extras):
        from pxr import Vt

        u = self.stage
        for i, r in enumerate(extras):
            path = "/World/Folded/s" + str(i)
            mesh = UsdGeom.Mesh.Define(u, path)
            m = mesh.GetPrim()
            a = r["data"]
            n = len(a)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a[:, :3], "f")))
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a[:, 3:6], "f")))
            mesh.SetNormalsInterpolation("vertex")
            mesh.CreateDoubleSidedAttr(True)
            mesh.CreateFaceVertexCountsAttr([3] * (n // 3))
            mesh.CreateFaceVertexIndicesAttr(list(range(n)))
            mesh.CreateSubdivisionSchemeAttr("none")
            if r["tex"]:
                UsdGeom.PrimvarsAPI(m).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
                ).Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(a[:, 6:8], "f")))
                material = UsdShade.Material(u.GetPrimAtPath("/World/RecordedSet/_materials/board"))
            else:
                root = "/World/Folded/material_" + str(i)
                material = UsdShade.Material.Define(u, root)
                s = UsdShade.Shader.Define(u, root + "/bsdf")
                s.CreateIdAttr("UsdPreviewSurface")
                s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*r["diffuse"]))
                s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(r["rough"]))
                material.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(m).Bind(material)
            if r["owner"]:
                self.extra.append((r["owner"], transform(m), I))
        return True

    def bake_context(self,variant):
        self.splats.SetActive(variant=='live')
        return True


    def room_test(self, variant, settings, steps):
        from .usd_assets import wall_texture, field

        if variant is not None:
            field(self.splats, **variant)
        if "walls" in settings:
            wall_texture(self.stage, settings["walls"])
        n = settings["bounces"]
        self.bounces(n, settings.get("spec", n), settings.get("indirect", True))
        self.switch(settings.get("led", False))
        for _ in range(steps):
            self.draw(1)

        def timed():
            now = time.perf_counter()
            self.draw(1)
            out = {k: x.get_data(do_array_copy=True) for k, x in self.rgb.items()}
            return (time.perf_counter() - now) * 1000, out

        out = [timed() for _ in range(3)]
        return [r[0] for r in out], out[-1][1]

    def backdrop(self, params, steps):
        from .usd_assets import wall_texture

        wall_texture(self.stage, params)
        for _ in range(steps):
            self.draw(1)
        return {k: x.get_data(do_array_copy=True) for k, x in self.rgb.items()}

    def latency(self, dst):
        from .latency import probe

        return probe(self, dst)

    def diagnostic(self, root):
        from .diagnose import run

        return run(self, Path(root))

    def close(self):
        if self.sensor is not None:
            self.sensor.close()
        self.sensor = None
        for k, prod in self.products.items():
            self.rgb[k].detach([prod])
            prod.destroy()
        self.rgb.clear()
        self.products.clear()
        omni.usd.get_context().close_stage()
        self.app.update()
