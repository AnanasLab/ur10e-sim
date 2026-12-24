"""View-dependent acrylic optics. All reflection matrices come from measured panels."""

from .model import *
from pathlib import Path
import moderngl as gl

HERE = Path(__file__).parent


def material_shader(code):
    return code.replace("#version 430", "#version 430\n#define STUDIO").replace(
        "// @optics", (HERE / "acrylic.glsl").read_text()
    )


def reflection(normal, offset):
    M = I.copy()
    M[:3, :3] -= 2 * np.outer(normal, normal)
    M[:3, 3] = -2 * normal * offset
    return M


def write_matrix(program, key, M):
    program[key].write(np.ascontiguousarray(M.T, dtype="f").tobytes())


class Optics:
    def __init__(self, raster):
        c = raster.ctx
        g = raster.program
        self.slice = {}
        self.background = {}
        self.g = g
        self.enabled = True
        for k, (fbo, copy) in raster.fbos.items():
            dim = tuple(max(16, round(x * 0.31)) for x in fbo.size)
            self.slice[k] = []
            for j in range(4):
                t = c.texture(dim, 4)
                t.repeat_x = t.repeat_y = False
                self.slice[k].append((c.framebuffer([t], c.depth_renderbuffer(dim)), t))
            t = c.texture(fbo.size, 4)
            t.repeat_x = t.repeat_y = False
            self.background[k] = (c.framebuffer([t]), t)
        self.walls = []
        Q = np.array(TABLE["Q"])
        center = np.array(TABLE["center"])
        for key, sgn in [
            ("guard_near", [1, 0, 0]),
            ("guard_far", [-1, 0, 0]),
            ("Clear_span_robot", [0, -1, 0]),
            ("Clear_span_outside", [0, 1, 0]),
        ]:
            vertices = np.vstack([m["vertices"] for m in STAND[key]])
            n = Q @ (np.sqrt(35) / 6 * np.array(sgn) + [0, 0, 1 / 6])
            d = -float(np.max(vertices @ n))
            self.walls.append(([*n, d], reflection(n, d)))
        n = Q[:, 2]
        self.surface = [*n, -center @ n]
        self.local = I.copy()
        self.local[:3, :3] = Q.T
        self.local[:3, 3] = -Q.T @ center
        write_matrix(g, "standFrame", self.local)
        g["bounds"].write(np.array([x[0] for x in self.walls], dtype="f").tobytes())
        for j in range(4):
            g["glassMirror" + str(j)].value = 5 + j
        g["behind"].value = 9

    def configure(self, p):
        g = self.g
        self.enabled = p.get("studioMirror", True)
        g["hasMirrors"].value = bool(self.enabled)
        # Wall opacity, reflection gain, roughness level, grazing gain.
        g["wallStyle"].value = tuple(p.get("studioWall", [0.69, 0.22, 1.35, 0.20]))
        # Base opacity, reflection gain, roughness level, emitter intensity.
        g["baseStyle"].value = tuple(p.get("studioBase", [0.928, 0.255, 0.85, 1.30]))
        # Ambient contact shadows and wall bounce.
        g["occlusion"].value = tuple(p.get("studioOcclusion", [0.68, 0.016, 0.28, 0.22]))
        g["finish"].value = tuple(p.get("studioFinish", [0.49, 0.68, 0.24, 0.05]))
        g["railLight"].value = tuple(p.get("studioStrip", [0.058, 1.55, 1.65, 0.007]))
        g["tint"].value = tuple(p.get("studioTint", [0.98, 1.0, 1.02, 1.0]))
        g["trimTone"].value = tuple(p.get("studioTrim", [1.0, 1.0, 1.0, 1.0]))
        # The footprint of each luminaire is resolved for smooth PMMA. The broader
        # wood lobe uses the radiometrically equivalent, smaller light rig.
        src = np.zeros((9, 7), "f")
        if "studioDiffusers" in p:
            src[:] = p["studioDiffusers"]
        g["panelLight"].write(np.ascontiguousarray(src[:, :3]).tobytes())
        g["panelFootprint"].write(np.ascontiguousarray(src[:, 3:]).tobytes())
        g["diffuseTrim"].value = tuple(p.get("studioDiffuserTrim", [0.0, 1.0, 1.0, 1.0]))
        g["through"].value = tuple(p.get("studioThrough", [0.0, 0.6, 0.0, 0.0]))

    def update(self, objects, full):
        g = self.g
        for tag in ("board", "clock"):
            name = tag.capitalize()
            g["present" + name].value = tag in objects
            T = objects[tag]["pose"] if tag in objects else I.copy()
            if tag == "board":
                if full:
                    g["extents"].value = (0.21625, 0.21, 0.015)
                else:
                    # Half-board placement is given at the top in square coordinates.
                    T = T @ mat([0.17375, 0.0735, -0.03])
                    g["extents"].value = (0.21625, 0.105, 0.03)
            write_matrix(g, tag + "Frame", np.linalg.inv(T))

    def mirror_passes(self, raster, k, T, VP, draw):
        g = self.g
        if not self.enabled:
            return
        g["reflectPass"].value = True
        for j, ((plane, M), (fbo, t)) in enumerate(zip(self.walls, self.slice[k])):
            # The reflector is an optical interface, not a second physical slab.
            g["surface"].value = tuple(plane)
            g["eye"].value = tuple((M @ T)[:3, 3])
            write_matrix(g, "vp", VP @ M)
            fbo.use()
            fbo.clear(0.25, 0.27, 0.29, 0.0, depth=1.0)
            for r in raster.groups:
                if not r[0]:
                    draw(r)
            t.build_mipmaps(0, 4)
            t.use(5 + j)
        g["reflectPass"].value = False
        g["surface"].value = tuple(self.surface)

    def transmission(self, raster, k, fbo):
        c = raster.ctx
        back, t = self.background[k]
        c.copy_framebuffer(back, fbo)
        t.build_mipmaps(0, 5)
        t.use(9)
        fbo.use()
        fbo.depth_mask = False
