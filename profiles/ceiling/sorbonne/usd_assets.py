"""Static room representations for RTX. One live representation at a time."""

from .model import *
from pxr import Sdf, UsdGeom, UsdShade, Gf, Vt


def field(prim, degree=3, gain=1.0, trim=0.0):
    b = np.load(ART / "surround/gaussian.npz")
    from .surround import detached

    mask = slice(None) if not trim else detached(b["xyz"], trim)
    q = b["qu"][mask]
    v = b["sh"][mask].copy()
    v[:, 0, :] = gain * v[:, 0, :] + (gain - 1.0) * 0.5 / 0.28209479
    v[:, 1:] *= gain
    xyz = b["xyz"][mask]
    d = b["scale"][mask].max(1) * 3.0
    arrays = {
        "positions": xyz,
        "scales": b["scale"][mask],
        "extent": np.stack([(xyz - d[:, None]).min(0), (xyz + d[:, None]).max(0)]),
        "radiance:sphericalHarmonicsCoefficients": v[:, : (degree + 1) ** 2, :].reshape(-1, 3),
    }
    for k, data in arrays.items():
        prim.GetAttribute(k).Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(data, "f")))
    prim.GetAttribute("orientations").Set(
        Vt.QuatfArray.FromNumpy(np.ascontiguousarray(np.roll(q, -1, axis=1), "f"))
    )
    prim.GetAttribute("opacities").Set(
        Vt.FloatArray.FromNumpy(np.ascontiguousarray(b["opacity"][mask], "f"))
    )
    prim.GetAttribute("radiance:sphericalHarmonicsDegree").Set(int(degree))
    b.close()


def new_mesh(stage, path, a):
    mesh = UsdGeom.Mesh.Define(stage, path)
    n = len(a)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a[:, :3], "f")))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a[:, 3:6], "f")))
    mesh.SetNormalsInterpolation("vertex")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(n // 3, 3, "i")))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(n, dtype="i")))
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(a[:, 6:8], "f"))
    )
    return mesh.GetPrim()


def proxy(stage):
    from .visual import room_meshes

    for v in room_meshes():
        key = Path(v["tex"]).stem
        mesh = new_mesh(stage, v["path"], v["data"])
        path = "/World/StaticRoom/Looks/" + key
        material = UsdShade.Material.Define(stage, path)
        s = UsdShade.Shader.Define(stage, path + "/surface")
        s.CreateIdAttr("UsdPreviewSurface")
        s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        st = UsdShade.Shader.Define(stage, path + "/uv")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(stage, path + "/texture")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(v["tex"]))
        tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tx.ConnectableAPI(), "rgb"
        )
        material.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material)


def room_params(quality):
    from .light import light

    options = light().get("backgrounds", {})
    if quality in ("rtx-low", "rtx-live"):
        return options.get("rtx-live", {})
    if quality == "rtx-room":
        return options.get("rtx-room", {})
    return options.get("rtx-now", {})


def configure_room(stage, quality):
    splats = stage.GetPrimAtPath("/World/RoomResidual")
    opts = room_params(quality)
    if opts.get("walls"):
        wall_texture(stage, opts["walls"])
    if opts.get("field"):
        splats.SetActive(True)
        field(splats, **opts["field"])
    elif quality == "rtx-proxy":
        splats.SetActive(False)
        proxy(stage)
    elif quality in ("rtx-room", "rtx-low", "rtx-live") or opts:
        splats.SetActive(True)
    else:
        splats.SetActive(True)
        field(splats)
    return splats


def wall_texture(stage, params):
    """Photometric transfer of the three pre-baked images with a linear multiplier."""
    for name in ("East", "Back", "Floor"):
        key = "/World/PhysicalStand/_materials/Baked_" + name
        p = UsdShade.Shader(stage.GetPrimAtPath(key + "/Principled_BSDF"))
        tex = UsdShade.Shader(stage.GetPrimAtPath(key + "/Image_Texture"))
        gain, diffuse, mask = params.get(name, params["all"])
        rgb = tex.GetOutput("rgb")
        # Preserve UV layout and texture colour space. The alpha edge defines the support.
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(gain, gain, gain, 1.0))
        for channel, want in [("diffuseColor", diffuse), ("emissiveColor", not diffuse)]:
            if want:
                p.GetInput(channel).ConnectToSource(rgb)
            else:
                p.GetInput(channel).DisconnectSource()
                p.GetInput(channel).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        if mask:
            p.GetInput("opacity").ConnectToSource(tex.GetOutput("a"))
        else:
            p.GetInput("opacity").DisconnectSource()
            p.GetInput("opacity").Set(1.0)
        p.GetInput("roughness").Set(1.0)
        p.GetInput("specular").Set(0.015)


def clock_geometry(stage, path, raised, texture_root=None):
    """Clock visible meshes in the same frame as the physics body."""
    from .clock import records

    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    for rec in records(raised):
        name = Path(rec["path"]).name
        prim = new_mesh(stage, path + "/" + name, rec["data"])
        loc = path + "/Looks/" + name
        mat = UsdShade.Material.Define(stage, loc)
        s = UsdShade.Shader.Define(stage, loc + "/surface")
        s.CreateIdAttr("UsdPreviewSurface")
        s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rec["rough"]))
        s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        col = s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        if not rec["tex"]:
            col.Set(Gf.Vec3f(*rec["diffuse"]))
        else:
            fn = rec["tex"] if texture_root is None else str(texture_root / Path(rec["tex"]).name)
            st = UsdShade.Shader.Define(stage, loc + "/uv")
            st.CreateIdAttr("UsdPrimvarReader_float2")
            st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            tx = UsdShade.Shader.Define(stage, loc + "/texture")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(fn))
            tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                st.ConnectableAPI(), "result"
            )
            tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            col.ConnectToSource(tx.ConnectableAPI(), "rgb")
        s.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    return root


def harness(stage, prefix):
    from .harness import record

    r = record()
    path = prefix + "/" + r["owner"] + "/Harness"
    prim = new_mesh(stage, path, r["data"])
    mat = UsdShade.Material.Define(stage, path + "/Rubber")
    sh = UsdShade.Shader.Define(stage, path + "/Rubber/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(r["rough"]))
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*r["diffuse"]))
    sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    return prim


def heads(stage):
    from .fasteners import heads as load_heads

    stand = stage.GetPrimAtPath("/World/PhysicalStand")
    old = [p for p in stand.GetChildren() if p.GetName().startswith("Zinc_screw_head")]
    assert len(old) == 24
    for p in old:
        UsdGeom.Imageable(p).MakeInvisible()
    r = load_heads()
    path = "/World/PhysicalStand/InnerHardware"
    prim = new_mesh(stage, path, r["data"])
    mat = UsdShade.Material.Define(stage, path + "/Zinc")
    sh = UsdShade.Shader.Define(stage, path + "/Zinc/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(r["rough"]))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(r["metal"]))
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*r["diffuse"]))
    sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    return prim
