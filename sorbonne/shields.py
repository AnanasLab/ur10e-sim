"""Panel-space atlas of diffuse occlusion by the fixed exterior brackets.

Bounds use the table frame, with 4 independent horizontal bands. There is
no projected camera data here. Gloss, moving lights and reflections are
evaluated by each renderer, separately from this matte term.
"""

from .model import TABLE, ART
import numpy as np
from pathlib import Path

KEYS = ("near", "far", "robot", "outside")
MATERIALS = ("Acrylic_guards", "Frosted_PMMA___long_backing")


def coordinates(xyz, side):
    j = KEYS.index(side)
    a = (xyz - np.asarray(TABLE["center"])) @ np.array(TABLE["Q"])
    return np.stack(
        (
            0.5 + a[..., int(j < 2)] / (0.735 if j < 2 else 1.47),
            0.25 * (j + (a[..., 2] + 0.025) / 0.256),
        ),
        axis=-1,
    )


def setup_uv(u):
    from pxr import Sdf, UsdGeom, Vt

    cache = UsdGeom.XformCache()
    root = "/World/PhysicalStand/guard_"
    for k in KEYS:
        for suffix in ("",) if k in KEYS[:2] else ("_panel_a", "_panel_b"):
            path = root + k + suffix
            name = path + "/" + Path(path).name
            p = u.GetPrimAtPath(name)
            mesh = UsdGeom.Mesh(p)
            t = np.array(cache.GetLocalToWorldTransform(p)).T
            v = np.asarray(mesh.GetPointsAttr().Get())
            a = v @ t[:3, :3].T + t[:3, 3]
            coords = coordinates(a, k)
            if np.min(coords) < 0 or np.max(coords) > 1:
                raise ValueError("Bad PMMA UV limits " + name)
            pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            )
            if pv.IsIndexed():
                pv.BlockIndices()
            pv.SetInterpolation("vertex")
            pv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(coords, "f")))


def apply(u, options, led):
    from pxr import Sdf, UsdShade

    base = Path(options.get("dir", ART / "shields"))
    for i, slot in enumerate(MATERIALS):
        shader = UsdShade.Shader(u.GetPrimAtPath("/World/PhysicalStand/_materials/" + slot + "/Optics"))
        for key in ("diffuse_reflection_color", "specular_transmission_color", "emission_color"):
            attr = shader.CreateInput(key + "_image", Sdf.ValueTypeNames.Asset)
            if key in options:
                attr.Set(Sdf.AssetPath(str(base / options[key])))
            elif attr.Get():
                attr.GetAttr().Block()
        active = bool(led and options.get("radiance", [0, 0])[i] > 0.0)
        shader.CreateInput("emission_weight", Sdf.ValueTypeNames.Float).Set(float(active))
        shader.CreateInput("emission_intensity", Sdf.ValueTypeNames.Float).Set(
            float(options.get("radiance", [0, 0])[i]) if led else 0.0
        )


def uv_record(r):
    a = r["data"].copy()
    a[:, 6:] = coordinates(a[:, :3], Path(r["path"]).name.split("_")[1])
    return dict(r, data=a)
