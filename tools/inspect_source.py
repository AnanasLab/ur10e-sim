import numpy as np, json, os, pathlib, hashlib, collections
from pathlib import Path as P

files = json.loads(P("source-map.json").read_text())
print(
    "missing or mismatched:",
    collections.Counter(
        (v["kind"], k.split("/")[-2])
        for k, v in files.items()
        if not P(v["dest"]).exists()
        or hashlib.sha256(P(v["dest"]).read_bytes()).hexdigest() != v["sha"]
    ).most_common(20),
)
from pxr import Usd, UsdGeom, UsdPhysics

u = Usd.Stage.Open("source/Isaac/PhysicalChess.usdc")
for p in u.GetPrimAtPath("/World").GetChildren():
    print(p.GetName(), len(list(Usd.PrimRange(p))))
for p in u.Traverse():
    if (
        p.HasAPI(UsdPhysics.RigidBodyAPI)
        or p.IsA(UsdGeom.Camera)
        or "Light" in p.GetTypeName()
        or ("led_strip" in p.GetName().lower() and p.IsA(UsdGeom.Mesh))
        or p.IsA(UsdPhysics.Scene)
    ):
        print(
            p.GetPath(),
            p.GetTypeName(),
            str(p.GetAppliedSchemas())[:90],
            np.round(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(p))[3, :3], 4),
            [x.GetName() for x in UsdGeom.Xformable(p).GetOrderedXformOps()]
            if p.IsA(UsdGeom.Xformable)
            else "",
            p.GetAttribute("clippingRange").Get(),
        )
for p in u.Traverse():
    if p.IsA(UsdGeom.Mesh) and "Robot" in str(p.GetPath()):
        print("r", p.GetPath())
for k in [
    "guard_far",
    "working_surface",
    "Clear_span_outside",
    "table_leg_00",
    "table_leg_00_slot_0__1",
    "Printed_corner",
]:
    f = next(P("source/mac/Documents/Codex/2026-12-09/new-chat-5/outputs/SceneAtlas").rglob(k + ".obj"))
    rows = f.read_text().splitlines()
    v = np.array([r.split()[1:4] for r in rows if r.startswith("v ")], float)
    print(
        k,
        v.shape,
        collections.Counter(len(r.split()) - 1 for r in rows if r.startswith("f ")),
        v.min(0),
        v.max(0),
    )
