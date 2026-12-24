"""Launched by Blender 4.5.3 in background mode. Never touches the saved blend."""

from pathlib import Path
import math, sys, os, time, traceback, bpy, bmesh
from mathutils import Matrix, Vector
import numpy as np
from multiprocessing.connection import Connection

t = time.perf_counter
conn = Connection(int(sys.argv[-2]))
dest = Path(sys.argv[-1])
flip = Matrix.Diagonal((1, -1, -1, 1))


class Stage:
    def init(self, info):
        self.info = info
        self.q = info["q"]
        self.lights = []
        self.rig = info["rig"]
        cfg = info["cfg"]
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.refresh_devices()
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        assert any(d.use for d in prefs.devices), "OptiX is not available"
        self.room = bpy.data.collections["Room | Gaussian splats"]
        self.scene = {k: bpy.data.scenes[k] for k in self.rig}
        self.group = bpy.data.collections.new("Replay props")
        self.fixed = []
        self.dynamic = []
        self.created = []
        arm = dict(
            zip(
                ("base", "shoulder", "upperarm", "forearm", "wrist1", "wrist2", "wrist3"),
                (
                    "base_link",
                    "shoulder_link",
                    "upper_arm_link",
                    "forearm_link",
                    "wrist_1_link",
                    "wrist_2_link",
                    "wrist_3_link",
                ),
            )
        )
        for o in bpy.data.collections["Robot"].objects:
            stem = o.name.split(".")[0]
            if stem in arm or o.name.startswith("Flange spacer"):
                o.hide_render = True
                continue
            key = arm.get(stem)
            if stem.startswith("robotiq_arg2f_140_"):
                key = ("right_" if o.name.endswith(".001") else "left_") + stem.split("_140_")[-1]
            elif o.name.startswith("Flange spacer"):
                key = "wrist_3_link"
            if not key:
                key = stem
            o.hide_render = not cfg["robot"]
            if cfg["robot"]:
                self.fixed.append((o, key, Matrix(info["links"][key]).inverted() @ o.matrix_world))
        for o in bpy.data.objects:
            if o.name.startswith("Rounded corner "):
                o.hide_render = True
            if o.name.startswith(("C1_fixed_near_", "C2_fixed_far_")) and not any(
                n in o.name for n in ("_mast", "_boom", "_led_strip", "_mount_top_plate")
            ):
                o.hide_render = True
        self.templates = {}
        for o in bpy.data.collections["Chess | recorded position"].objects:
            if o.name.endswith("_finger_pad"):
                o.hide_render = not cfg["robot"]
                if cfg["robot"]:
                    self.fixed.append(
                        (o, o.name, Matrix(info["links"][o.name]).inverted() @ o.matrix_world)
                    )
            elif o.name.startswith("Piece "):
                o.hide_render = True
                _, sq, s = o.name.split(" ")
                self.templates[s] = o.data
            else:
                o.hide_render = not cfg["chess"]
                key = "board" if o.name.startswith("Chessboard") else "clock"
                if key == "clock":
                    o.hide_render = True
                elif cfg["chess"]:
                    self.fixed.append(
                        (o, key, Matrix(info["initial"][key]["pose"]).inverted() @ o.matrix_world)
                    )
        for k, s in self.scene.items():
            s.collection.children.link(self.group)
            s.render.use_persistent_data = True
            s.cycles.device = "GPU"
            s.cycles.samples = 6 if self.q == "cycles-preview" else 28
            s.cycles.use_denoising = True
            s.cycles.seed = cfg["seed"] % 100000
            s.render.use_motion_blur = False
            s.render.resolution_percentage = 100
            s.render.image_settings.file_format = "PNG"
            s.render.image_settings.color_mode = "RGB"
            s.render.image_settings.color_depth = "8"
            s.render.image_settings.compression = 8
            self.optics(k, self.rig[k])
            s.render.use_compositing = False
            s.cycles.denoiser = "OPTIX"
            s.cycles.use_adaptive_sampling = False
            s.view_settings.view_transform = "Standard"
            # Raw is the 8-bit display transform. The response and distortion run on the host.
        for i in range(3):
            L = bpy.data.lights.new("Simulation strip " + str(i), "AREA")
            L.shape = "RECTANGLE"
            L.color = (0.90, 0.96, 1.0)
            o = bpy.data.objects.new(L.name, L)
            self.group.objects.link(o)
            self.lights.append(o)
        self.configure(info["params"], info["led"])
        return True

    def optics(self, k, rig):
        s = self.scene[k]
        cam = s.camera.data
        w, h = rig["size"]
        K = rig["K"]
        fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
        s.render.resolution_x = w
        s.render.resolution_y = h
        s.render.pixel_aspect_x = max(1.0, fy / fx)
        s.render.pixel_aspect_y = max(1.0, fx / fy)
        cam.sensor_fit = "HORIZONTAL"
        cam.lens = cam.sensor_width * fx / w
        cam.shift_x = (0.5 * w - 0.5 - cx) / w
        cam.shift_y = (cy + 0.5 - 0.5 * h) / w * fx / fy
        cam.clip_start = rig["near"]
        return True

    def geometry(self, name, a):
        m = bpy.data.meshes.new(name)
        N = len(a)
        m.vertices.add(N)
        m.vertices.foreach_set("co", a[:, :3].copy().ravel())
        m.loops.add(N)
        m.loops.foreach_set("vertex_index", np.arange(N, dtype=np.int32))
        m.polygons.add(N // 3)
        m.polygons.foreach_set("loop_start", np.arange(0, N, 3, dtype=np.int32))
        m.update()
        uv = m.uv_layers.new()
        uv.data.foreach_set("uv", a[:, 6:8].copy().ravel())
        o = bpy.data.objects.new(name, m)
        self.group.objects.link(o)
        return o

    def caps(self, buf):
        old = [o for o in bpy.data.objects if o.name.startswith("Zinc screw head")]
        assert len(old) == 24, len(old)
        for o in old:
            o.hide_render = True
        a = np.frombuffer(buf, np.float32).reshape(-1, 8)
        o = self.geometry("ZincCaps", a)
        o.data.materials.append(old[0].data.materials[0])
        return True

    def arm(self, k, name, rgb, rough, metallic, buf):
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
        if k:
            self.fixed.append((o,k,Matrix.Identity(4)))
        return True

    def details(self, d):
        for k, path, buf in d:
            a = np.frombuffer(buf, np.float32).reshape(-1, 8)
            o = self.geometry(path.split("/")[-1], a)
            mat = bpy.data.materials.new("shell")
            mat.diffuse_color = (
                (0.055, 0.058, 0.062, 1.0) if "plate" not in path else (0.25, 0.245, 0.242, 1.0)
            )
            if path.endswith("/Harness"):
                mat.diffuse_color = (0.008, 0.0075, 0.007, 1.0)
            o.data.materials.append(mat)
            self.fixed.append((o, k, Matrix.Identity(4)))
        return True

    def surround(self, d):
        self.room.hide_render = True
        for path, tex, buf in d:
            a = np.frombuffer(buf, np.float32).reshape(-1, 8)
            o = self.geometry(path.split("/")[-1], a)
            mat = bpy.data.materials.new("room")
            mat.use_nodes = True
            nodes = mat.node_tree.nodes
            links = mat.node_tree.links
            tx = nodes.new("ShaderNodeTexImage")
            tx.image = bpy.data.images.load(tex, check_existing=True)
            out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
            e = nodes.new("ShaderNodeEmission")
            e.inputs[1].default_value = 1.5
            links.new(tx.outputs[0], e.inputs[0])
            links.new(e.outputs[0], out.inputs[0])
            o.data.materials.append(mat)
            o.visible_diffuse = False
            o.visible_shadow = False
        return True

    def folded(self, rig, meshes):
        self.optics("shoulder_down", rig)
        bpy.data.collections["Calibration"].hide_render = False
        for o in bpy.data.collections["Calibration"].objects:
            o.hide_render = False
        for k, r, buf in meshes:
            a = np.frombuffer(buf, np.float32).reshape(-1, 8)
            o = self.geometry("Replay board " + r["material"], a)
            if r["material"] == "board":
                m = bpy.data.materials["board"]
            else:
                m = bpy.data.materials.new(r["material"])
                m.use_nodes = True
                b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
                b.inputs["Base Color"].default_value = (*r["diffuse"], 1.0)
                b.inputs["Roughness"].default_value = r["rough"]
                if k == "pawn":
                    o.data.polygons.foreach_set("use_smooth", np.ones(len(a) // 3, dtype=bool))
                    o.data.normals_split_custom_set_from_vertices(a[:, 3:6].tolist())
            o.data.materials.append(m)
            self.fixed.append((o, k, Matrix.Identity(4)))
        return True

    def configure(self, p, led):
        for k, s in self.scene.items():
            s.view_settings.exposure = p.get("blenderExposure", -1.0)
            s.render.resolution_percentage = int(p.get("scale", 100))
            s.cycles.samples = p.get("samples", 6 if self.q == "cycles-preview" else 28)
            s.world.color = (p.get("blenderWorld", 0.14),) * 3
        for i, (x, y, z, w, h, power) in enumerate(p["lights"]):
            o = bpy.data.objects["Ceiling fit " + str(i + 1)]
            o.location = (x, y, z)
            o.data.size = w
            o.data.size_y = h
            o.data.energy = power
        shader = lambda name: (
            next(
                n for n in bpy.data.materials[name].node_tree.nodes if n.type == "BSDF_PRINCIPLED"
            ).inputs
        )
        g = shader("board")
        g["Roughness"].default_value = p["rough"]
        g["Specular IOR Level"].default_value = p["spec"]
        g["Coat Weight"].default_value = p["coat"]
        g["Coat Roughness"].default_value = p["coatRoughness"]
        for name, c, r, tr in [
            ("Acrylic base", "base", "floor", "trans"),
            ("Acrylic base | scattering underside", "base", None, "trans"),
            ("Frosted PMMA | long backing", "wall", "frost", "wall_trans"),
            ("Clear PMMA | inner sheet", None, "glass", "clear_trans"),
            ("Acrylic guards", "short", "short_rough", "guard_trans"),
        ]:
            bs = shader(name)
            if c:
                bs["Base Color"].default_value = (*p[c], 1.0)
            if r and r in p:
                bs["Roughness"].default_value = p[r]
            if tr in p:
                bs["Transmission Weight"].default_value = p[tr]
        v = shader("Archive LED diffuser")
        v["Emission Color"].default_value = (0.85, 0.93, 1.0, 1.0)
        v["Emission Strength"].default_value = p.get("blenderEmission", 8.0) if led else 0.0
        for i, o in enumerate(self.lights):
            x, y, z, h = p["ledPoints"][i]
            o.location = (x, y, z)
            o.rotation_euler = (
                Vector((0, 0, -1) if not i else (1 if i == 1 else -1, 0, 0))
                .to_track_quat("-Z", "Y")
                .to_euler()
            )
            o.data.size = h if i == 0 else p["ledWidth"]
            o.data.size_y = p["ledWidth"] if i == 0 else h
            o.data.energy = p.get("blenderLED", 6.0) if led else 0.0
            o.hide_render = not led
        return True

    def setup(self, specs, dial=()):
        for o, m, mat in self.created:
            bpy.data.objects.remove(o, do_unlink=True)
            if m:
                bpy.data.meshes.remove(m)
            if mat:
                bpy.data.materials.remove(mat)
        self.created = []
        self.dynamic = []
        for path, rough, diff, tex, buf in dial:
            a = np.frombuffer(buf, np.float32).reshape(-1, 8)
            o = self.geometry("Clock " + path.split("/")[-1], a)
            o.data.normals_split_custom_set_from_vertices(a[:, 3:6].tolist())
            mat = bpy.data.materials.new("Dial")
            mat.use_nodes = True
            nodes = mat.node_tree.nodes
            edges = mat.node_tree.links
            bs = next(n for n in nodes if n.type == "BSDF_PRINCIPLED").inputs
            bs["Base Color"].default_value = (*diff, 1.0)
            bs["Roughness"].default_value = rough
            if tex:
                img = nodes.new("ShaderNodeTexImage")
                img.image = bpy.data.images.load(tex, check_existing=True)
                edges.new(img.outputs[0], bs["Base Color"])
            o.data.materials.append(mat)
            self.created.append((o, o.data, mat))
            self.dynamic.append((o, "clock", Matrix.Identity(4)))
        for k, s in specs.items():
            if s.get("builtin"):
                continue
            if s["kind"] == "piece":
                o = bpy.data.objects.new("Replay " + k, self.templates[s["symbol"]])
                self.created.append((o, None, None))
            else:
                m = bpy.data.meshes.new(k)
                b = bmesh.new()
                if s["kind"] == "box":
                    bmesh.ops.create_cube(b, size=1.0)
                    bmesh.ops.scale(b, verts=list(b.verts), vec=Vector(s["size"]))
                else:
                    bmesh.ops.create_icosphere(b, subdivisions=4, radius=s["size"])
                b.to_mesh(m)
                b.free()
                mat = bpy.data.materials.new(k)
                mat.diffuse_color = (*s.get("color", [0.6, 0.21, 0.03]), 1.0)
                m.materials.append(mat)
                o = bpy.data.objects.new("Replay " + k, m)
                self.created.append((o, m, mat))
            self.group.objects.link(o)
            self.dynamic.append((o, k, Matrix.Identity(4)))
        return True

    def draw(self, tfs, cams):
        a = t()
        for o, k, m in self.fixed + self.dynamic:
            o.matrix_world = Matrix(tfs[k]) @ m
        for k, s in self.scene.items():
            s.camera.matrix_world = Matrix(cams[k]) @ flip
        b = t()
        for k, s in self.scene.items():
            s.render.filepath = str(dest / (k + ".png"))
            bpy.ops.render.render(scene=s.name, write_still=True)
        return dict(update=b - a, render=t() - b, read=0.0)


stage = Stage()
while True:
    try:
        op, args = conn.recv()
    except EOFError:
        break
    if op == "close":
        break
    try:
        conn.send((True, getattr(stage, op)(*args)))
    except BaseException:
        conn.send((False, traceback.format_exc()))
conn.close()
