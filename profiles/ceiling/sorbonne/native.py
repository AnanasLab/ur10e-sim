"""Native MuJoCo EGL via mjv_updateScene + mjr_render. A separate render model
keeps optical meshes, camera edits and GL options outside of dynamics."""

from .visual import *
from .mj import mj, ET, fmt, pose
import time, os
from hashlib import sha256
from pathlib import Path
import cv2 as cv


def meshfile(data):
    key = sha256(data.tobytes()).hexdigest()[:20]
    path = ART / "msh" / (key + ".msh")
    if not path.is_file():
        path.parent.mkdir(exist_ok=True)
        a = np.ascontiguousarray(data, dtype="f")
        _, idx, face = np.unique(a.view("V32").ravel(), return_index=True, return_inverse=True)
        v = a[idx]
        pts = v[:, :3].astype(float)
        if len(pts) < 4 or np.linalg.eigvalsh(np.cov(pts.T))[0] < 1e-14:
            w = v[0].copy()
            w[:3] = pts.mean(0) + 0.0001 * np.cross(pts[1] - pts[0], pts[2] - pts[0]) / (
                np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])) + 1.0e-20
            )
            v = np.vstack([v, w])
        out = path.with_suffix(f".{os.getpid()}.part")
        with out.open("wb") as f:
            np.array([len(v)] * 3 + [len(face) // 3], "i").tofile(f)
            v[:, :3].tofile(f)
            v[:, 3:6].tofile(f)
            v[:, 6:].tofile(f)
            face.astype("i").tofile(f)
        out.replace(path)
    return path


def subdivide(a, levels):
    # MuJoCo classic shades vertices. Subdivide only near-field broad specular faces.
    for _ in range(levels):
        v = a.reshape(-1, 3, 8)
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        p, q, r = 0.5 * (x + y), 0.5 * (y + z), 0.5 * (z + x)
        a = np.stack([x, p, r, p, y, q, r, q, z, p, q, r], axis=1).reshape(-1, 8)
    return a


def vertex_data(mesh):
    a = mesh["data"].copy()
    a[:, 7] = 1.0 - a[:, 7]
    if mesh["material"] == "Baked_East" and a[:, 3].mean() > 0:
        # The USD is two-sided. Classic GL culls the face whose original
        # winding points out of the surveyed room. Retain the UVs per vertex.
        a = a.reshape(-1, 3, 8)[:, [0, 2, 1], :].reshape(-1, 8)
        a[:, 3:6] *= -1.0
    if mesh["material"] == "board":
        a = subdivide(a, 6)
    if mesh["material"] in (
        "Acrylic_base",
        "Frosted_PMMA___long_backing",
        "Acrylic_guards",
        "Clear_PMMA___inner_sheet",
    ):
        # With transparent objects native GL has no per-triangle sorting.
        # Keep the inside (visible) face last, without changing collision geometry.
        v = a.reshape(-1, 3, 8)
        front = (
            np.array(TABLE["Q"])[:, 2]
            if mesh["material"] == "Acrylic_base"
            else at_table(0.0, 0.0, 0.04) - v[:, :, :3].mean((0, 1))
        )
        v = v[np.argsort(v[:, :, 3:6].mean(1) @ front, kind="stable")]
        a = v.reshape(-1, 8)
    if mesh["material"] == "Acrylic_base":
        v = a.reshape(-1, 3, 8)
        long = (
            np.max(np.linalg.norm(v[:, :, :3] - np.roll(v[:, :, :3], 1, axis=1), axis=2), axis=1) > 0.09
        )
        a = np.concatenate([subdivide(v[long].reshape(-1, 8), 4), v[~long].reshape(-1, 8)])
    return a


def add_plane(asset, world, L, settings):
    T = mat(at_table(0.0, 0.0, 0.00024))
    T[:3, :3] = np.array(TABLE["Q"])
    if settings.get("plateTone"):
        from .plate import TEX, W, H

        ET.SubElement(
            asset,
            "texture",
            name=TEX,
            type="2d",
            builtin="flat",
            width=str(W),
            height=str(H),
            rgb1="1 1 1",
            rgb2="1 1 1",
        )
        texture = dict(texture=TEX, texuniform="false", texrepeat="1 1")
    else:
        texture = {}
    ET.SubElement(
        asset,
        "material",
        **texture,
        name="specular",
        rgba=".38 .4 .42 1",
        reflectance=".22",
        specular=".035",
        shininess=".99",
    )
    ET.SubElement(
        world,
        "geom",
        name="mirror",
        type="plane",
        size=".747 .369 .04",
        material="specular",
        contype="0",
        conaffinity="0",
        group="1",
        mass="0",
        **pose(T),
    )
    ET.SubElement(asset, "material", name="panel", rgba="1 1 1 1", emission="1")
    for j, panel in enumerate(settings.get("panels", L)):
        x, y, z, dx, dy, p = panel[:6]
        ET.SubElement(
            world,
            "geom",
            name="active_panel_" + str(j),
            type="box",
            size=fmt([dx / 2, dy / 2, 0.006]),
            material="panel",
            contype="0",
            conaffinity="0",
            group="1",
            mass="0",
            pos=fmt([x, y, z + 0.016]),
        )


def visuals(cfg, root, bodies, items, links, meshes=None, params_mj=None):
    from .gl import attr
    from .light import light

    world = root.find("worldbody")
    asset = root.find("asset")
    root.append(
        ET.fromstring(
            '<visual><global offwidth="1920" offheight="1080"/><quality shadowsize="2048" offsamples="2"/><headlight diffuse=".105 .105 .105" ambient=".36 .36 .36" specular=".002 .002 .002"/><map znear=".001" zfar="40" shadowclip="3" shadowscale="1.1"/></visual>'
        )
    )
    root.append(ET.fromstring('<statistic center="0 -.76 0" extent="1.5"/>'))
    from .mjlight import install, parameters
    from .surround import trim_triangles

    settings = parameters() if params_mj is None else params_mj
    trim = settings.get("roomProfile", {}).get("trim", 0.0)
    textures = set()
    from itertools import chain

    for j, r in enumerate(chain(records(cfg, items) if meshes is None else meshes, room_meshes())):
        if trim and r["material"].startswith("Baked_view_"):
            r = trim_triangles(r, trim)
            if not len(r["data"]):
                continue
        tex = r["tex"]
        name = r["material"]
        m = "visual" + str(j) + "__" + name
        prop, diff = attr(r)
        a = prop[1]
        col = np.array(diff)
        if name == "Acrylic_base":
            a = 0.91
            col *= 0.30
        if name == "Clear_PMMA___inner_sheet":
            a = 0.034
            col *= 0.75
        if name == "Frosted_PMMA___long_backing":
            a = 0.55
            col *= 0.70
        if name == "Acrylic_guards":
            a = 0.53
            col *= 0.71
        if name == "strip" and cfg.led:
            col = np.ones(3)
        if name in ("Anodized_aluminium", "LinkGrey"):
            col *= 0.51
        shine = max(0.01, 0.7 - prop[2])
        params = dict(
            specular=str(0.19 if name in ("ivory", "ebony") else 0.093),
            shininess=str(shine),
            emission="0.",
        )
        if name.startswith(("NVIDIA_", "Rig1290_")):
            # Classic MuJoCo uses Phong. Store PBR values as well for modern viewers.
            metal, rough = float(r["metal"]), float(r["rough"])
            params.update(metallic=str(metal), roughness=str(rough),
                          specular=str(.04*(1.-metal)+metal*float(np.mean(col))),
                          shininess=str(min(1., (2./max(rough, .08)**4 - 2.) / 128.)))
        if name == "Acrylic_base":
            params.update(shininess=".99", specular=".076")
        if name.startswith("Baked_"):
            params.update(emission=".17", specular="0")
        if name == "strip" and cfg.led:
            params["emission"] = "1"
        if tex:
            t = Path(tex).stem
            if t not in textures:
                ET.SubElement(asset, "texture", name=t, type="2d", file=str(USD / "textures" / tex))
                textures.add(t)
            params["texture"] = t
            if name == "board":
                col = np.ones(3)
                params.update(emission=".195", specular=".02")
            else:
                col = np.ones(3) * (0.68 if name.startswith("Baked_") else 1.0)
        ET.SubElement(asset, "material", name=m, rgba=fmt([*np.clip(col, 0, 1) ** 0.49, a]), **params)
        data = vertex_data(r)
        if name.startswith("Baked_view_") and settings.get("roomProfile", {}).get("unlit"):
            # These patches already carry measured radiance. Suppress the
            # second incidence term from the overhead lights in classic GL.
            data[:, 3:6] = (0.0, 0.0, -1.0)
        path = meshfile(data)
        ET.SubElement(asset, "mesh", name=m, file=str(path), inertia="shell")
        obj = bodies[r["owner"]] if r["owner"] else world
        ET.SubElement(
            obj,
            "geom",
            name=m,
            type="mesh",
            mesh=m,
            material=m,
            contype="0",
            conaffinity="0",
            group="1",
            mass="0",
        )
        if name == "board":
            coat = data.copy()
            coat[:, :3] += coat[:, 3:6] * 0.00011
            key = "lacquer"
            ET.SubElement(asset, "mesh", name=key, file=str(meshfile(coat)), inertia="shell")
            ET.SubElement(
                asset,
                "material",
                name=key,
                rgba=".14 .12 .10 .27",
                specular="1",
                shininess=".91",
                emission="0",
            )
            ET.SubElement(
                obj,
                "geom",
                name=key,
                type="mesh",
                mesh=key,
                material=key,
                contype="0",
                conaffinity="0",
                group="1",
                mass="0",
            )
    L = settings.get("lights", light("raster")["lights"])
    add_plane(asset, world, L, settings)
    for i, (x, y, z, dx, dy, p) in enumerate(L):
        ET.SubElement(
            world,
            "light",
            name=f"key{i}",
            pos=fmt([x, y, z]),
            dir=fmt(at_table() - [x, y, z]),
            type="spot",
            cutoff="64",
            exponent="1.25",
            castshadow="true" if i == 0 else "false",
            attenuation="1 0 0",
            diffuse=fmt(np.ones(3) * p * 0.0059),
            specular=fmt(np.ones(3) * p * 0.025),
        )
    if cfg.led:
        ET.SubElement(
            world,
            "light",
            name="strip",
            pos="0 -1.11 1.11",
            dir="0 .3 -1",
            type="spot",
            cutoff="64",
            exponent="1.25",
            attenuation=".45 .5 .12",
            diffuse=".118 .126 .138",
            specular=".17 .19 .21",
            castshadow="false",
        )
    install(root, L, cfg.led, settings)
    for k, T in cameras(last(fk(Q0, 0))).items():
        r = RIG[k]
        w, h = r["size"]
        K = np.array(r["K"])
        parent = r["parent"]
        if cfg.robot and parent:
            base = bodies[parent]
            T = np.array(r["T_parent_optical"])
        else:
            base = world
        ET.SubElement(
            base,
            "camera",
            name=k,
            **pose(T @ np.diag([1, -1, -1, 1])),
            resolution=fmt([w, h]),
            sensorsize=fmt([w * 0.004, h * 0.004]),
            focalpixel=fmt([K[0, 0], K[1, 1]]),
            principalpixel=fmt([w * 0.5 - 0.5 - K[0, 2], h * 0.5 - 0.5 - K[1, 2]]),
        )


def make(cfg, items, meshes=None, params_mj=None):
    root = ET.fromstring(
        '<mujoco model="SorbonneVisual"><compiler angle="radian"/><asset/><worldbody/></mujoco>'
    )
    world = root.find("worldbody")
    bodies = {}
    links = last(fk(Q0, 0)) if cfg.robot else {}
    for k, T in dict(links, **{k: s["pose"] for k, s in items.items()}).items():
        bodies[k] = ET.SubElement(world, "body", name=k, mocap="true", **pose(T))
    visuals(cfg, root, bodies, items, links, meshes, params_mj)
    return ET.tostring(root, encoding="unicode")


class Native:
    def __init__(self, cfg, quality, led):
        import dataclasses

        self.cfg = dataclasses.replace(cfg, led=led)
        self.quality = quality
        self.gl = None
        self.signature = None
        self.scale = 0.5 if quality == "mj-low" else 1.0
        self.rig = {k: RIG[k] for k in cfg.cameras}

    def reset(self, specs):
        sig = str(
            [
                (k, v["kind"], v["size"], v.get("color"), v.get("symbol"), v.get("raised"))
                for k, v in specs.items()
            ]
        )
        if self.signature != sig:
            self.load(make(self.cfg, specs), sig)
        from .plate import apply

        apply(self, specs)

    def load(self, xml, sig=None):
        self.close()
        self.plate_key = None
        m = self.m = mj.MjModel.from_xml_string(xml)
        self.d = mj.MjData(m)
        self.gl = mj.GLContext(1920, 1080)
        self.gl.make_current()
        self.c = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100)
        from OpenGL import GL

        GL.glLightModeli(GL.GL_LIGHT_MODEL_LOCAL_VIEWER, GL.GL_TRUE)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.c)
        self.scn = mj.MjvScene(m, maxgeom=2000)
        self.cam = mj.MjvCamera()
        self.opt = mj.MjvOption()
        self.names = [m.body(i).name for i in range(m.nbody) if m.body(i).mocapid[0] >= 0]
        self.ids = [m.body(k).mocapid[0] for k in self.names]
        self.signature = sig

    def capture(self, links, cams, objects):
        t = time.perf_counter()
        self.gl.make_current()
        m, d = self.m, self.d
        scn = self.scn
        tfs = dict(links, **{k: s["pose"] for k, s in objects.items()})
        if self.names:
            x = np.stack([tfs[k] for k in self.names])
            d.mocap_pos[self.ids] = x[:, :3, 3]
            d.mocap_quat[self.ids] = np.roll(R.from_matrix(x[:, :3, :3]).as_quat(), 1, axis=1)
        mj.mj_forward(m, d)
        mj.mjv_updateScene(m, d, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, scn)
        scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = self.quality != "mj-low"
        scn.flags[mj.mjtRndFlag.mjRND_CULL_FACE] = True
        a = time.perf_counter()
        draw = read = 0
        images = {}
        for k in self.cfg.cameras:
            T = cams[k]
            r = self.rig[k]
            w, h = r["size"]
            K = np.array(r["K"])
            n = r["near"]
            for cam in scn.camera:
                cam.pos[:] = T[:3, 3]
                cam.forward[:] = T[:3, 2]
                cam.up[:] = -T[:3, 1]
                cam.frustum_near = n
                cam.frustum_far = 60.0
                cam.frustum_top = (K[1, 2] + 0.5) * n / K[1, 1]
                cam.frustum_bottom = (K[1, 2] + 0.5 - h) * n / K[1, 1]
                cam.frustum_center = (w / 2 - 0.5 - K[0, 2]) * n / K[0, 0]
                cam.frustum_width = 0.5 * w * n / K[0, 0]
            W, H = round(w * self.scale), round(h * self.scale)
            view = mj.MjrRect(0, 0, W, H)
            b = time.perf_counter()
            mj.mjr_render(view, scn, self.c)
            c = time.perf_counter()
            buf = np.empty((H, W, 3), np.uint8)
            mj.mjr_readPixels(buf, None, view, self.c)
            images[k] = buf[::-1]
            draw += c - b
            read += time.perf_counter() - c
        return images, dict(update=a - t, render=draw, read=read)

    def close(self):
        if self.gl is not None:
            self.gl.make_current()
            self.c.free()
            self.gl.free()
            self.gl = None
            self.signature = None
