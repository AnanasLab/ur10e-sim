"""One physical lighting description, separate renderer transforms."""

from .paths import *
import numpy as np
from copy import deepcopy


def reference():
    return dict(
        read(ATLAS / "outputs/LightFit/parameters.json"),
        iso=100.0,
        dome=90000.0,
        coat=0.12,
        coatRoughness=0.2282,
        strip=0.82,
        ledERP=30000.0,
        ledWidth=0.014,
        ledEmission=0.0,
        ledPoints=[
            [-0.008, -1.117, 1.114, 1.42],
            [-0.704, -1.11, 0.493, 1.24],
            [0.696, -1.11, 0.493, 1.24],
        ],
    )


def light(family="rtx"):
    fn = ART / ("light.json" if family == "rtx" else "light-" + family + ".json")
    if fn.is_file():
        return dict(reference(), **read(fn))
    return reference()


def configure(u, params, led, leds=()):
    """Update an Isaac stage, leaving all optics and poses untouched."""
    from pxr import UsdLux, UsdShade, UsdGeom, Gf, Sdf

    for i, (x, y, z, dx, dy, power) in enumerate(params["lights"]):
        path = "/World/PhysicalStand/Ceiling_fit_" + str(i + 1)
        p = u.GetPrimAtPath(path)
        if not p:
            continue
        L = UsdLux.RectLight(u.GetPrimAtPath(path + "/Ceiling_fit_" + str(i + 1)))
        p.GetAttribute("xformOp:translate").Set(Gf.Vec3d(x, y, z))
        L.GetWidthAttr().Set(float(dx))
        L.GetHeightAttr().Set(float(dy))
        L.GetIntensityAttr().Set(float(power * 5000 / np.pi))
    for p in u.Traverse():
        if p.IsA(UsdLux.DomeLight):
            UsdLux.DomeLight(p).GetIntensityAttr().Set(float(params["dome"]))
    for name, color, trans, rough in [
        ("Acrylic_base", "base", "trans", "floor"),
        ("Acrylic_base___scattering_underside", "base", "trans", None),
        ("Frosted_PMMA___long_backing", "wall", "wall_trans", "frost"),
        ("Acrylic_guards", "short", "guard_trans", None),
    ]:
        opt = u.GetPrimAtPath("/World/PhysicalStand/_materials/" + name + "/Optics")
        if not opt:
            continue
        if rough:
            opt.GetAttribute("inputs:specular_reflection_roughness").Set(float(params[rough]))
        if trans in params:
            opt.GetAttribute("inputs:specular_transmission_weight").Set(float(params[trans]))
        for field in ("specular_transmission_color", "diffuse_reflection_color"):
            opt.GetAttribute("inputs:" + field).Set(Gf.Vec3f(*params[color]))
    for name in ("Clear_PMMA___inner_sheet", "Frosted_PMMA___long_backing", "Acrylic_guards"):
        opt = u.GetPrimAtPath("/World/PhysicalStand/_materials/" + name + "/Optics")
        if not opt:
            continue
        clear = name.startswith("Clear")
        opt.GetAttribute("inputs:thin_walled").Set(
            bool(params.get("thin_clear" if clear else "thin_frost", False))
        )
        if clear:
            opt.GetAttribute("inputs:specular_reflection_roughness").Set(float(params["glass"]))
            opt.GetAttribute("inputs:specular_transmission_weight").Set(
                float(params.get("clear_trans", 1.0))
            )
        if name.startswith("Acrylic"):
            opt.GetAttribute("inputs:thin_walled").Set(
                bool(params.get("thin_short", params.get("thin_frost", False)))
            )
            opt.GetAttribute("inputs:specular_reflection_roughness").Set(
                float(params.get("short_rough", 0.45))
            )
        if not clear:
            prefix = "short" if name.startswith("Acrylic") else "frost"
            opt.GetAttribute("inputs:diffuse_reflection_weight").Set(
                float(params.get(prefix + "_diffuse", 1.0))
            )
            opt.GetAttribute("inputs:specular_reflection_weight").Set(
                float(params.get(prefix + "_weight", 1.0))
            )
            if prefix + "_through" in params:
                opt.GetAttribute("inputs:specular_transmission_color").Set(
                    Gf.Vec3f(*params[prefix + "_through"])
                )
    m = u.GetPrimAtPath("/World/RecordedSet/_materials/board/Principled_BSDF")
    if m:
        for field, key in [
            ("roughness", "rough"),
            ("specular", "spec"),
            ("clearcoat", "coat"),
            ("clearcoatRoughness", "coatRoughness"),
        ]:
            m.GetAttribute("inputs:" + field).Set(float(params[key]))
    m = u.GetPrimAtPath("/World/PhysicalStand/_materials/Archive_LED_diffuser/Principled_BSDF")
    if m:
        e = params["ledEmission"] if led else 0.0
        m.CreateAttribute("inputs:emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(float(0.9 * e), float(0.96 * e), float(e))
        )
    for i, L in enumerate(leds):
        x, y, z, h = params["ledPoints"][i]
        t = np.eye(4)
        t[:3, 3] = [x, y, z]
        if i:
            t[:3, :3] = np.column_stack(
                ([0, 0, 1], [0, 1 if i == 1 else -1, 0], [-1 if i == 1 else 1, 0, 0])
            )
        L.GetPrim().GetAttribute("xformOp:transform").Set(Gf.Matrix4d(*t.T.ravel().tolist()))
        L.GetWidthAttr().Set(float(h))
        L.GetHeightAttr().Set(float(params["ledWidth"]))
        L.GetIntensityAttr().Set(float(params["ledERP"]) if led else 0.0)

    if "shield" in params:
        from .shields import apply

        apply(u, params["shield"], led)
    if "sheet_shader" in params:
        panels(u, params["sheet_shader"])


def panels(u, profile):
    """Alternative single-interface approximation for the optical surfaces only."""
    from pxr import UsdShade, UsdGeom, Gf, Sdf, Usd

    root = "/World/PhysicalStand/"
    for slot, name in [
        ("short", "Acrylic_guards"),
        ("frost", "Frosted_PMMA___long_backing"),
        ("glass", "Clear_PMMA___inner_sheet"),
    ]:
        original = UsdShade.Material(u.GetPrimAtPath(root + "_materials/" + name))
        path = root + "_materials/Sheet_" + slot
        mat = UsdShade.Material.Define(u, path)
        sh = UsdShade.Shader.Define(u, path + "/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        item = profile.get(slot)
        if item:
            alpha, rough, col, spec = item
            sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(alpha))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            sh.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(float(spec))
            sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.49)
            sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        for p in Usd.PrimRange(u.GetPrimAtPath("/World/PhysicalStand")):
            if not p.IsA(UsdGeom.Mesh):
                continue
            api = UsdShade.MaterialBindingAPI(p)
            a = api.ComputeBoundMaterial()[0]
            if a and a.GetPath() in [mat.GetPath(), original.GetPath()]:
                dest = mat if item else original
                if a.GetPath() != dest.GetPath():
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(dest)
