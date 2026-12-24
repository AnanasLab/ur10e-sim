"""Assemble a portable USD with one physics owner for each rendered body."""

from tools.export import *
from sorbonne.usd_assets import field
from sorbonne.light import light, configure
from pxr import Sdf, Usd, UsdUtils, UsdGeom, UsdShade, UsdLux, Gf, UsdPhysics


def world(p):
    return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(p)).T.copy()


def xf(p, T):
    x = UsdGeom.Xformable(p)
    x.ClearXformOpOrder()
    x.MakeMatrixXform().Set(Gf.Matrix4d(*T.T.ravel().tolist()))


def clean(root):
    # The source contains an older set of physics components. The only active
    # colliders and masses belong to the simulation layer generated through Env.
    blocked = []
    for p in list(Usd.PrimRange(root)):
        if p.IsA(UsdGeom.Camera) or str(p.GetTypeName()).startswith("Physics"):
            blocked.append(p.GetPath())
            continue
        if p.IsA(UsdGeom.Gprim):
            if UsdGeom.Imageable(p).ComputeVisibility() == "invisible" or UsdGeom.Imageable(
                p
            ).ComputePurpose() not in ("default", "render"):
                blocked.append(p.GetPath())
                continue
        for a in list(p.GetProperties()):
            if a.GetName().lower().startswith(("physics:", "physx", "material:binding:physics")):
                p.RemoveProperty(a.GetName())
        api = p.GetMetadata("apiSchemas")
        if api:
            names = [k for k in api.GetAppliedItems() if not k.lower().startswith(("physics", "physx"))]
            if names:
                p.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(names))
            else:
                p.ClearMetadata("apiSchemas")
    for path in reversed(blocked):
        root.GetStage().RemovePrim(path)


def camera(u, k, t, base):
    r = RIG[k]
    w, h = r["size"]
    K = np.array(r["K"])
    f = 18.0
    c = UsdGeom.Camera.Define(u, base + "/" + k)
    xf(c.GetPrim(), t @ np.diag([1.0, -1.0, -1.0, 1.0]))
    c.CreateFocalLengthAttr(f)
    c.CreateHorizontalApertureAttr(f * w / K[0, 0])
    c.CreateVerticalApertureAttr(f * h / K[1, 1])
    c.CreateHorizontalApertureOffsetAttr(f * (w * 0.5 - 0.5 - K[0, 2]) / K[0, 0])
    c.CreateVerticalApertureOffsetAttr(f * (K[1, 2] + 0.5 - h * 0.5) / K[1, 1])
    c.CreateClippingRangeAttr(Gf.Vec2f(float(r["near"]), 1000.0))
    return str(c.GetPath())


def light_setup(u, cfg):
    lamps = []
    for i in range(3):
        model = UsdLux.RectLight.Define(u, f"/World/LED/Strip{i}")
        model.CreateWidthAttr(1.42)
        model.CreateHeightAttr(0.014)
        model.CreateIntensityAttr(0.0)
        model.CreateColorAttr(Gf.Vec3f(0.9, 0.96, 1.0))
        model.AddTransformOp().Set(Gf.Matrix4d(1.0))
        lamps.append(model)
    settings = light()
    if "shield" in settings:
        from sorbonne.shields import setup_uv

        setup_uv(u)
        for key in ("diffuse_reflection_color", "specular_transmission_color", "emission_color"):
            f = settings["shield"].get(key)
            if f:
                asset(ART / "shields" / f, OUT / "isaac" / "textures" / f)
        settings["shield"]["dir"] = "textures"
    configure(u, settings, cfg.led, lamps)
    opts = settings.get("backgrounds", {}).get("rtx-now", {})
    if opts.get("walls"):
        from sorbonne.usd_assets import wall_texture

        wall_texture(u, opts["walls"])
    return dict(
        iso=float(settings["iso"]), maxBounces=10, maxSpecularAndTransmissionBounces=10, led=cfg.led
    )


def usd(cfg, name):
    d = OUT / "isaac"
    d.mkdir(parents=True, exist_ok=True)
    for p in (USD / "textures").iterdir():
        if p.is_file():
            asset(p, d / "textures" / p.name)
    src = Usd.Stage.Open(str(USD / "PhysicalChess.usdc"))
    dst = d / (name + ".usdc")
    data = ART / "native" / (name + ".usdc")
    if not data.exists() and name in ("chess", "chess_led"):
        data = ART / "chess.usdc"
    assert data.exists(), data
    stage = Usd.Stage.Open(str(data))
    u = Usd.Stage.CreateInMemory()
    u.GetRootLayer().TransferContent(stage.GetRootLayer())
    u.SetTimeCodesPerSecond(15)
    u.SetFramesPerSecond(15)
    u.SetStartTimeCode(0)
    u.SetEndTimeCode(150.0)
    # Hide collision shapes only. Physics is independent of render purpose.
    colliders = []
    for p in list(u.Traverse()):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append(str(p.GetPath()))
            UsdGeom.Imageable(p).CreateVisibilityAttr().Set("invisible")
            UsdGeom.Imageable(p).CreatePurposeAttr().Set("guide")

    def cp(source, dest=None):
        target = dest or source
        assert Sdf.CopySpec(src.GetRootLayer(), Sdf.Path(source), u.GetRootLayer(), Sdf.Path(target))
        p = u.GetPrimAtPath(target)
        clean(p)
        return p

    cp("/World/PhysicalStand")
    from sorbonne.usd_assets import heads

    heads(u)
    opts = light().get("backgrounds", {}).get("rtx-now", {})
    room_path = d / "room.usdc"
    if not room_path.exists() or room_path.stat().st_mtime < max(
        (ART / "surround/gaussian.npz").stat().st_mtime, (ART / "light.json").stat().st_mtime
    ):
        layer = Usd.Stage.CreateInMemory()
        assert Sdf.CopySpec(
            src.GetRootLayer(),
            Sdf.Path("/World/RoomResidual"),
            layer.GetRootLayer(),
            Sdf.Path("/Background"),
        )
        p = layer.GetPrimAtPath("/Background")
        field(p, **(opts.get("field") or {}))
        layer.SetDefaultPrim(p)
        UsdGeom.SetStageUpAxis(layer, "Z")
        UsdGeom.SetStageMetersPerUnit(layer, 1.0)
        assert layer.GetRootLayer().Export(str(room_path))
    # Author an absolute reference while in memory, then relativize it on save.
    u.OverridePrim("/World/RoomResidual").GetReferences().AddReference(str(room_path))
    links = last(fk(Q0, 0))
    cams = cameras(links)
    if cfg.robot:
        cp("/World/RobotLooks")
        for k, t in links.items():
            srcpath = "/World/UR10e/" + k
            if not src.GetPrimAtPath(srcpath):
                continue
            base = "/World/Robot/" + k
            p = cp(srcpath, base + "/Visual")
            xf(p, I)
            assert np.max(abs(world(p) - t)) < 2.0e-6
        from sorbonne.usd_assets import harness

        harness(u, "/World/Robot")
    items = objects(cfg, {})
    if cfg.chess:
        UsdGeom.Xform.Define(u, "/World/RecordedSet")
        cp("/World/RecordedSet/_materials")
        for part in src.GetPrimAtPath("/World/RecordedSet").GetChildren():
            if not part.IsA(UsdGeom.Xform):
                continue
            label = part.GetName()
            key = (
                "piece_" + label.split("_")[1]
                if label.startswith("Piece_")
                else "board"
                if label.startswith("Chessboard")
                else "clock"
            )
            if key == "clock":
                continue
            ptr = "/World/Props/" + key + "/V_" + label
            p = cp(str(part.GetPath()), ptr)
            xf(p, np.linalg.inv(items[key]["pose"]) @ world(part))
            assert np.max(abs(world(p) - world(part))) < 3.0e-6
        from sorbonne.usd_assets import clock_geometry

        for p in (ART / "leap").glob("lcd_*.png"):
            asset(p, d / "textures" / p.name)
        clock_geometry(u, "/World/Props/clock/Dial", items["clock"]["raised"], Path("textures"))
    for key, s in items.items():
        if "builtin" in s or s["kind"] == "piece":
            continue
        ptr = "/World/Props/" + key + "/Visual"
        if s["kind"] == "box":
            z = UsdGeom.Cube.Define(u, ptr)
            z.CreateSizeAttr(1.0)
            z.AddScaleOp().Set(Gf.Vec3f(*s["size"]))
        else:
            z = UsdGeom.Sphere.Define(u, ptr)
            z.CreateRadiusAttr(s["size"])
        z.CreateDisplayColorAttr([Gf.Vec3f(*s.get("color", [0.6, 0.21, 0.03]))])
    optics = {}
    for k in CAMERAS:
        parent = RIG[k]["parent"]
        if cfg.robot and parent:
            base = "/World/Robot/" + parent + "/Rig"
            t = np.array(RIG[k]["T_parent_optical"])
        else:
            base = "/World/Rig"
            t = cams[k]
        optics[k] = camera(u, k, t, base)
        assert (
            np.max(abs(world(u.GetPrimAtPath(optics[k])) @ np.diag([1.0, -1.0, -1.0, 1.0]) - cams[k]))
            < 2e-6
        )
    cfg_light = light_setup(u, cfg)
    info = dict(
        cameras=optics,
        lighting=cfg_light,
        physics_hz=cfg.physics_hz,
        observation_hz=cfg.hz,
        robot=cfg.robot,
        chess=cfg.chess,
    )
    u.GetRootLayer().customLayerData = {"sorbonne": json.dumps(info, ensure_ascii=False)}
    export = Sdf.Layer.CreateAnonymous("export.usdc")
    export.TransferContent(u.GetRootLayer())
    UsdUtils.ModifyAssetPaths(export, lambda a: "./room.usdc" if a == str(room_path) else a)
    assert export.Export(str(dst))
    test = Usd.Stage.Open(str(dst))
    assert test.GetDefaultPrim().GetPath() == Sdf.Path("/World")
    assert set(colliders) == {
        str(p.GetPath()) for p in test.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
    }
    rigid = [p for p in test.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert len(rigid) == sum(not s["fixed"] for s in items.values()) + (len(links) if cfg.robot else 0)
    pts = test.GetPrimAtPath("/World/RoomResidual").GetAttribute("positions").Get()
    from sorbonne.surround import detached

    trim = (opts.get("field") or {}).get("trim", 0.0)
    xyz = np.load(ART / "surround/gaussian.npz")["xyz"]
    expected = int(detached(xyz, trim).sum()) if trim else len(xyz)
    assert len(pts) == expected and len(pts) > 0
    issues = []
    for p in test.Traverse():
        for a in p.GetAttributes():
            if a.GetTypeName() == Sdf.ValueTypeNames.Asset and (val := a.Get()):
                if val.path not in ("OmniSurface.mdl", "OmniPBR.mdl") and not val.resolvedPath:
                    issues.append(str(val))
        for rel in p.GetRelationships():
            if rel.GetName().startswith("material:binding"):
                for dstp in rel.GetTargets():
                    if not test.GetPrimAtPath(dstp):
                        issues.append(str(dstp))
    assert not issues, sorted(set(issues))
    assert len([p for p in test.Traverse() if p.IsA(UsdGeom.Camera)]) == 4
    info.update(colliders=len(colliders), bodies=len(rigid), splats=len(pts), size=dst.stat().st_size)
    write(d / (name + ".json"), info)
    print(dst, info["colliders"], info["bodies"], info["size"])
    return info
