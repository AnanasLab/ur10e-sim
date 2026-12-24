"""Batched EGL renderer for either solver. No rasterized pose caching."""

import sys, time, collections
from .visual import *
from .light import light
from PIL import Image
from .gauss import GAUSS_VERT, GAUSS_FRAG

sys.path.insert(0, str(ROOT / "cache/gllib"))
import moderngl as gl

HERE = Path(__file__).parent
DEPTH = """#version 430
layout(std430,binding=3) readonly buffer Matrices { mat4 model[]; };
in vec3 pos;
in float index;
uniform mat4 vp;
void main(){gl_Position=vp*model[int(index+.5)]*vec4(pos,1.);}
"""


def uniform(p, k, m):
    p[k].write(np.ascontiguousarray(m.T, dtype="f").tobytes())


def lookat(eye, center):
    z = eye - center
    z /= np.linalg.norm(z)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    v = I.copy()
    v[:3, :3] = np.stack([x, np.cross(z, x), z])
    v[:3, 3] = -v[:3, :3] @ eye
    return v


def attr(r):
    m = r["material"]
    code = 0
    al = 1.0
    diff = r["diffuse"]
    if m.startswith("Baked_"):
        code = 1
    elif m.startswith(("NVIDIA_", "Rig1290_")):
        # The arm is opaque. Keep the two PBR scalars in the per-face attributes.
        return (16.0 + float(r["metal"]), 1.0, float(r["rough"])), diff
    elif m == "board":
        code = 2
    elif m == "Acrylic_base":
        code = 3
        al = 0.5
    elif m == "Clear_PMMA___inner_sheet":
        code = 4
        al = 0.05
    elif m == "Frosted_PMMA___long_backing":
        code = 5
        al = 0.37
    elif m == "Acrylic_guards":
        code = 12
        al = 0.32
    elif m == "strip":
        code = 6
    elif m in ("ivory", "ebony", "pale"):
        code = 7
    elif m in ("Anodized_aluminium", "LinkGrey", "Fasteners"):
        code = 8
    elif m == "screen":
        code = 9
    elif m == "rim":
        code = 10
    elif m == "burgundy":
        code = 11
    elif m == "Archive_Ceiling_diffusers":
        diff = (1.0, 1.0, 1.0)
    return (code, al, r["rough"] or 0.3), diff


MODES = {
    "draft": (0.5, 0, False, 0),
    "fast": (1.0, 0, False, 0),
    "soft": (1.0, 4, True, 0),
    "room": (1.0, 4, True, 1),
    "sh3": (1.0, 4, True, 3),
    "studio": (1.0, 4, True, 3),
}


class Raster:
    def __init__(self, cfg, quality, led):
        self.cfg = cfg
        self.q = quality
        self.led = led
        self.scale, self.samples, self.soft, self.degree = MODES[quality]
        self.ctx = None
        self.signature = None
        self.optics = None
        self.rig = {k: RIG[k] for k in cfg.cameras}

    def reset(self, specs):
        sig = str(
            [
                (k, v["kind"], v["size"], v.get("color"), v.get("symbol"), v.get("raised"))
                for k, v in specs.items()
            ]
        )
        if sig == self.signature:
            return
        self.close()
        self.make(list(records(self.cfg, specs)))
        self.signature = sig

    def make(self, meshes):
        from .surround import select, trim_triangles

        profile = getattr(self, "room_override", None)
        if profile is None:
            family = light("studio" if self.q == "studio" else "raster")
            profile = family.get("roomProfiles", {}).get(self.q, family.get("roomProfile", {}))
        self.room_profile = profile
        trim = profile.get("trim", 0.0)
        if not self.degree:
            extra = [trim_triangles(m, trim) if trim else m for m in room_meshes()]
            meshes = [*meshes, *(m for m in extra if len(m["data"]))]
        self.ctx = c = gl.create_standalone_context(require=430, backend="egl")
        self.driver = c.info["GL_RENDERER"]
        self.cnt = 0
        self.tex = {}
        self.groups = []
        self.fbos = {}
        self.owners = [""]
        frag = (HERE / "mesh.frag").read_text()
        if self.q == "studio":
            from .studio import material_shader

            frag = material_shader(frag)
        self.program = g = c.program(
            vertex_shader=(HERE / "mesh.vert").read_text(), fragment_shader=frag
        )
        self.zp = c.program(vertex_shader=DEPTH, fragment_shader="#version 430\nvoid main(){}")
        d = collections.defaultdict(list)
        for r in meshes:
            owner = r["owner"]
            if owner not in self.owners:
                self.owners.append(owner)
            index = self.owners.index(owner)
            prop, diff = attr(r)
            v = r["data"]
            tex = r["tex"]
            if tex and tex not in self.tex:
                path = Path(tex) if "/" in tex else USD / "textures" / tex
                im = Image.open(path).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                self.tex[tex] = c.texture(im.size, 4, im.tobytes())
                self.tex[tex].build_mipmaps()
                self.tex[tex].repeat_x = self.tex[tex].repeat_y = False
            if prop[0] == 1:
                group = {"Baked_Floor": 0, "Baked_East": 1, "Baked_Back": 1}.get(r["material"], 2)
                prop = (1.0, 1.0, float(group))
            key = (prop[1] < 1, tex, r["path"] if prop[1] < 1 else "")
            d[key].append(
                np.column_stack([v, np.broadcast_to(np.array([*diff, *prop, index], "f"), (len(v), 7))])
            )
        self.matrices = c.buffer(reserve=64 * len(self.owners))
        self.matrices.bind_to_storage_buffer(3)
        for (trans, tex, path), lst in d.items():
            a = np.concatenate(lst).astype("f")
            buf = c.buffer(a.tobytes())
            vao = c.vertex_array(
                g, [(buf, "3f 3f 2f 3f 3f 1f", "pos", "nrm", "uv", "albedo", "code", "index")]
            )
            shadow = (
                None
                if trans or (tex and tex not in ("Veneer.png", "ch_display.png"))
                else c.vertex_array(self.zp, [(buf, "3f 44x 1f", "pos", "index")])
            )
            self.groups.append((trans, tex, vao, shadow, a[:, :3].mean(0)))
        self.allocate()
        zsize = 2048 if self.soft else 1024
        self.depth = c.depth_texture((zsize, zsize))
        self.depth.repeat_x = False
        self.depth.repeat_y = False
        self.depth.compare_func = "<="
        self.shadow = c.framebuffer(depth_attachment=self.depth)
        g["tex"].value = 0
        g["shadow"].value = 1
        g["led"].value = self.led
        g["soft"].value = self.soft
        self.mirrors = {}
        self.coating = {}
        g["coatPass"].value = False
        g["coatTex"].value = 4
        g["coatActive"].value = False
        g["mirrorTex"].value = 2
        g["reflectPass"].value = False
        n = np.array(TABLE["Q"])[:, 2]
        p = np.array(TABLE["center"])
        g["surface"].value = (*n, -p @ n)
        self.mirror = I.copy()
        self.mirror[:3, :3] -= 2 * np.outer(n, n)
        self.mirror[:3, 3] = 2 * n * (n @ p)
        self.ao = c.buffer(reserve=16 * 256)
        self.ao.bind_to_storage_buffer(5)
        if self.soft:
            for k, (fbo, copy) in self.fbos.items():
                wh = tuple(max(1, round(v * 0.4)) for v in fbo.size)
                tx = c.texture(wh, 4)
                tx.repeat_x = tx.repeat_y = False
                self.mirrors[k] = (c.framebuffer([tx], c.depth_renderbuffer(wh)), tx)
                dim = tuple(max(8, round(v * 0.25)) for v in fbo.size)
                ct = c.texture(dim, 4)
                ct.repeat_x = ct.repeat_y = False
                self.coating[k] = (c.framebuffer([ct], c.depth_renderbuffer(dim)), ct)
        if self.q == "studio":
            from .studio import Optics

            self.optics = Optics(self)
        self.lighting(
            light("studio") if self.optics and (ART / "light-studio.json").exists() else light("raster")
        )
        if self.degree:
            if self.degree == 3:
                field = select(np.load(ART / "surround" / "field.npy"), profile)
            else:
                x = np.fromfile(SRC / "Residual.splat", np.float32).reshape(-1, 8)
                b = x.view("u1")
                axes = (
                    R.from_quat(np.roll(b[:, 28:].astype("f") - 128, -1, axis=1)).as_matrix()
                    * x[:, None, 3:6]
                )
                co = axes @ axes.transpose(0, 2, 1)
                field = np.zeros((len(x), 58), "f")
                field[:, :3] = x[:, :3]
                field[:, 3:9] = co[:, (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]
                field[:, 9] = b[:, 27] / 255
                field[:, 10:13] = (b[:, 24:27] / 255 - 0.5) / 0.28209479
            field[:, 10:13] = 0.73 * field[:, 10:13] - 0.135 / 0.28209479
            field[:, 13:] *= 0.73
            self.xyz = field[:, :3].copy()
            self.field = c.buffer(field.tobytes())
            self.field.bind_to_storage_buffer(0)
            self.gauss = c.program(vertex_shader=GAUSS_VERT, fragment_shader=GAUSS_FRAG)
            self.quads = c.vertex_array(self.gauss, [])
            self.order = {}
            self.keys = {}

    def allocate(self):
        c = self.ctx
        for k, r in self.rig.items():
            wh = tuple(round(n * self.scale) for n in r["size"])
            fbo = c.framebuffer(
                [c.renderbuffer(wh, 4, samples=self.samples)],
                c.depth_renderbuffer(wh, samples=self.samples),
            )
            self.fbos[k] = fbo, c.simple_framebuffer(wh, components=4) if self.samples else None

    def lighting(self, f):
        g = self.program
        L = np.array(f["lights"], float)
        if self.optics:
            self.optics.configure(f)
        g["lamp"].write(L[:, :3].astype("f").tobytes())
        e = L[:, 5] / (L[:, 3] * L[:, 4])
        lsp = np.column_stack([L[:, 3:5], e / 86.0])
        g["lampSizePower"].write(lsp.astype("f").tobytes())
        g["secondary"].value = tuple(f.get("rasterSecondary", [0.0, 0.0, 0.45, 0.65]))
        self.coat = f.get("rasterCoat", [0.0, 0.0, 2.0, 0.0])
        g["coatParams"].value = tuple(self.coat)
        g["varnish"].value = f["rough"]
        g["stripPower"].value = f.get("strip", 0.82)
        g["controls"].value = tuple(f.get("rasterLighting", [0.33, 0.68, 0.70, 1.0]))
        g["glaze"].value = tuple(f.get("rasterAcrylic", [0.51, 0.033, 0.31, 0.33]))
        g["boardStyle"].value = tuple(f.get("rasterBoard", [1.0, 1.0, 1.0, 0.51]))
        g["reflections"].value = tuple(f.get("rasterSpec", [1.0, 1.0, 0.39, 0.24]))
        g["extraLight"].value = tuple(f.get("rasterLED", [0.24, 0.42, 1.4, 0.95]))
        g["ledPose"].write(np.array(f["ledPoints"], "f").tobytes())
        g["materials"].value = tuple(f.get("rasterMaterial", [0.40, 0.29, 0.020, 1.0]))
        g["room"].value = tuple(f.get("rasterRoom", [0.78, 0.78, 0.78, 0.68]))
        g["roomGains"].value = tuple(self.room_profile.get("channels", [1.0, 1.0, 1.0]))
        P = projection(dict(near=0.25, size=[1, 1], K=[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1]]))
        self.shadowVP = P @ lookat(L[0, :3], at_table())
        uniform(g, "shadowVP", self.shadowVP)
        uniform(self.zp, "vp", self.shadowVP)

    def splat(self, k, view, proj, eye, fbo):
        program = self.gauss
        uniform(program, "view", view)
        uniform(program, "proj", proj)
        program["eye"].value = tuple(eye)
        program["size"].value = fbo.size
        key = view[2, :3].astype("f").tobytes()
        if self.keys.get(k) != key:
            depth = self.xyz @ view[2, :3].astype("f")
            keys = (np.clip((depth + 12.0) * 4200, 0, 65535)).astype(np.uint16)
            indices = np.argsort(keys, kind="stable").astype("u4")
            if k not in self.order:
                self.order[k] = self.ctx.buffer(indices.tobytes())
            else:
                self.order[k].write(indices.tobytes())
            self.keys[k] = key
        self.order[k].bind_to_storage_buffer(1)
        self.quads.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=len(self.xyz))

    def capture(self, links, cams, objects):
        t = time.perf_counter()
        c = self.ctx
        g = self.program
        c.__enter__()
        tables = dict(links, **{k: s["pose"] for k, s in objects.items()})
        tables[""] = I
        self.matrices.write(np.stack([tables[k].T for k in self.owners]).astype("f").tobytes())
        self.matrices.bind_to_storage_buffer(3)
        self.ao.bind_to_storage_buffer(5)
        n = 0
        if self.soft and "board" in objects:
            nkeys = [k for k in objects if k.startswith("piece_") or k == "pawn"][:256]
            n = len(nkeys)
            if n:
                pts = np.array([[*tables[k][:3, 3], 0.0145] for k in nkeys], dtype="f")
                self.ao.write(pts.tobytes())
        g["pieceCount"].value = n
        coated = self.soft and "board" in objects and (self.coat[1] > 0 or self.coat[3] > 0)
        g["coatActive"].value = coated
        if coated:
            B = objects["board"]["pose"]
            N = B[:3, 2]
            # Regular board is anchored at the centre, diagnostic board at its top face.
            top = B[:3, 3] + N * (0.015 if self.cfg.chess else 0.0)
            g["boardPlane"].value = (*N, -top @ N)
            projection_mirror = I.copy()
            projection_mirror[:3, :3] -= 2 * np.outer(N, N)
            projection_mirror[:3, 3] = 2 * N * float(N @ top)
        if self.optics:
            self.optics.update(objects, self.cfg.chess)
        if self.degree:
            self.field.bind_to_storage_buffer(0)
        c.enable_only(gl.DEPTH_TEST)
        self.shadow.use()
        self.shadow.clear(depth=1)
        for _, _, _, shadow, _ in self.groups:
            if shadow:
                shadow.render()
        self.depth.use(1)
        c.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA

        def draw(row):
            _, tex, vao, _, _ = row
            g["textured"].value = tex is not None
            if tex:
                self.tex[tex].use(0)
            vao.render()

        a = time.perf_counter()
        for k, (fbo, copy) in self.fbos.items():
            T = cams[k]
            V = np.diag([1, -1, -1, 1]) @ np.linalg.inv(T)
            P = projection(self.rig[k])
            c.enable_only(gl.DEPTH_TEST)
            if coated:
                cf, ct = self.coating[k]
                g["coatPass"].value = True
                cf.use()
                cf.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
                uniform(g, "vp", P @ V @ projection_mirror)
                for row in self.groups:
                    if not row[0] and row[1] is None:
                        draw(row)
                g["coatPass"].value = False
                ct.build_mipmaps(0, 4)
                ct.use(4)
            if self.soft:
                mf, tx = self.mirrors[k]
                g["reflectPass"].value = True
                mf.use()
                mf.clear(0.16, 0.18, 0.20, 0.0, depth=1.0)
                g["eye"].value = tuple((self.mirror @ T)[:3, 3])
                uniform(g, "vp", P @ V @ self.mirror)
                for row in self.groups:
                    if not row[0]:
                        draw(row)
                g["reflectPass"].value = False
                if self.optics:
                    tx.build_mipmaps(0, 4)
                    self.optics.mirror_passes(self, k, T, P @ V, draw)
                tx.use(2)
            g["viewport"].value = tuple(fbo.size)
            fbo.use()
            fbo.depth_mask = True
            fbo.clear(0.26, 0.26, 0.25, 1.0, depth=1.0)
            g["eye"].value = tuple(T[:3, 3])
            uniform(g, "vp", P @ V)
            for row in self.groups:
                if not row[0]:
                    draw(row)
            c.enable(gl.BLEND)
            fbo.depth_mask = False
            if self.degree:
                self.splat(k, V, P, T[:3, 3], fbo)
            if self.optics:
                self.optics.transmission(self, k, fbo)
            for row in sorted((r for r in self.groups if r[0]), key=lambda r: V[2, :3] @ r[4]):
                draw(row)
            fbo.depth_mask = True
            c.disable(gl.BLEND)
            if copy:
                c.copy_framebuffer(copy, fbo)
        b = time.perf_counter()
        ims = {}
        for k, (fbo, copy) in self.fbos.items():
            w, h = fbo.size
            ims[k] = np.frombuffer((copy or fbo).read(components=4, alignment=1), np.uint8).reshape(
                h, w, 4
            )[::-1]
        return ims, dict(update=a - t, render=b - a, read=time.perf_counter() - b)

    def close(self):
        if self.ctx:
            self.ctx.__enter__()
            try:
                self.ctx.finish()
            finally:
                # EGL postpones destruction while a context is bound to this thread.
                self.ctx.__exit__(None, None, None)
                self.ctx.release()
                self.ctx = None
                self.signature = None
            self.groups = []
            self.tex = {}
            self.fbos = {}
            self.mirrors = {}
            self.order = {}
            self.coating = {}
            self.optics = None
