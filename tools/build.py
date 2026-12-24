"""Compile shared convex contact geometry. No inherited arm_model.world."""

from parts import *
from sorbonne.paths import *
from pxr import Usd, UsdGeom, UsdShade
from scipy.spatial.transform import Rotation
import shutil

ART.mkdir(exist_ok=True)


def hull(v):
    v = np.unique(np.round(v, 9), axis=0)
    h = ConvexHull(v)
    v = v[h.vertices]
    h = ConvexHull(v)
    f = h.simplices.copy()
    a, b, c = v[f].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip, ::-1]
    return dict(vertices=v.tolist(), faces=f.tolist())


def merge(poly):
    parts = list(sh.get_parts(sh.constrained_delaunay_triangles(poly)))
    assert abs(sum(p.area for p in parts) - poly.area) < 1e-8
    while True:
        work = []
        skip = set()
        changed = False
        tree = sh.STRtree(parts)
        for i, p in enumerate(parts):
            if i in skip:
                continue
            for j in sorted(tree.query(p)):
                if j <= i or j in skip:
                    continue
                q = parts[j]
                u = sh.union(p, q)
                if u.geom_type == "Polygon" and abs(u.convex_hull.area - u.area) < 1e-13:
                    p = u.convex_hull
                    skip.add(j)
                    changed = True
            work.append(p)
        if not changed:
            return parts
        parts = work


stand = {}
stats = {}
probes = []
for f in [
    *sorted((atlas / "Colliders").glob("*.obj")),
    *sorted((atlas / "VisualCorners").glob("*.obj")),
]:
    key = f.stem
    m = obj(f)
    pieces = []
    if key.startswith(("Clear", "guard_outside", "guard_robot", "Printed")):
        poly, R, lo, hi, n = section(m, "Printed" in key)
        tol = 0.00008 if "Printed" in key else 0.000105
        p = poly.simplify(tol, preserve_topology=True)

        def world(pts, d):
            return np.c_[pts, np.full(len(pts), d)] @ R.T @ Q.T + center

        convex = merge(p)
        for t in convex:
            pts = np.array(t.exterior.coords[:-1])
            pieces.append(hull(np.vstack([world(pts, d) for d in [lo, hi]])))
        for ring in poly.interiors:
            c = np.array(ring.centroid.coords)
            assert all(t.distance(ring.centroid) > 0.0035 for t in convex)
            probes.append(dict(key=key, kind="hole", at=world(c, (lo + hi) / 2)[0].tolist()))
        if "Printed" in key:
            free = sh.difference(poly.convex_hull, poly)
            point = sh.maximum_inscribed_circle(free).coords[0]
            probes.append(
                dict(key=key, kind="inside_arc", at=world([point], (lo + hi) / 2)[0].tolist())
            )
            hit = sh.maximum_inscribed_circle(poly).coords[0]
            probes.append(dict(key=key, kind="solid", at=world([hit], (lo + hi) / 2)[0].tolist()))
        else:
            hit = np.array(poly.representative_point().coords)
            probes.append(dict(key=key, kind="solid", at=world(hit, (lo + hi) / 2)[0].tolist()))
        stats[key] = dict(
            holes=len(poly.interiors),
            volume_ratio=float(sum(t.area for t in convex) / poly.area),
            profile_hausdorff_mm=1000 * sh.hausdorff_distance(poly.boundary, p.boundary),
            span_mm=1000 * (hi - lo),
        )
    elif "bolts" in key:
        pieces = [hull(t.vertices) for t in m.split(only_watertight=False)]
    else:
        pieces = [hull(m.vertices)]
    stand[key] = pieces
    stats.setdefault(key, {}).update(
        parts=len(pieces),
        vertices=len(m.vertices),
        bounds=m.bounds.tolist(),
        source_convex_ratio=float(m.volume / m.convex_hull.volume),
    )
assert len(stand) == 79
write(ART / "stand.json", stand)
write(ART / "probes.json", probes)
write(RESULT / "decomposition.json", stats)
print("Stand", len(stand), sum(map(len, stand.values())), len(probes))
arm = read(CHESS / "arm_model.json")
arm = {k: arm[k] for k in ["bodies", "attachments", "pre_angles", "ignored_self"]}
for g in arm["attachments"]:
    if g["name"].endswith("_finger_pad"):
        g["size"] = [0.027, 0.065, 0.0075]  # URDF visual used for contact metrology
    if "vertices" in g:
        g.update(hull(g.pop("vertices")))
        g.pop("triangles", None)
write(ART / "robot.json", arm)
ch = read(CHESS / "assets/shapes.json")
for sym, s in ch.items():
    for g in s["collision"]:
        if g["type"] == "mesh":
            m = trimesh.load(CHESS / "assets" / (g["mesh"] + ".stl"))
            g.update(hull(m.vertices))
        else:
            g["size"] = float(g["size"])
            g["pos"] = list(map(float, g.get("pos", "0 0 0").split()))
write(ART / "pieces.json", ch)
u = Usd.Stage.Open(str(USD / "PhysicalChess.usdc"))
cache = UsdGeom.XformCache()


def xf(p):
    return np.array(cache.GetLocalToWorldTransform(p)).T.copy()


rig = read(USD / "cameras.json")
scene = read(ATLAS / "work/four/scene.json")
for k, path in rig["paths"].items():
    p = u.GetPrimAtPath(path)
    T = xf(p) @ np.diag([1, -1, -1, 1])
    print(k, "USD/4 error", np.max(abs(T - scene["cams"][k][0])))
    c = rig["cameras"][k]
    c["near"] = float(UsdGeom.Camera(p).GetClippingRangeAttr().Get()[0])
    if k == "wrist":
        c["near"] = 0.025  # D405 housing ends at 19.9 mm at the calibrated pose
    c["T_reference"] = scene["cams"][k][0]
    c["K"], c["D"], c["size"] = scene["cams"][k][1:]
write(ART / "rig.json", rig)
write(ART / "scene.json", scene)
write(
    ART / "table.json",
    dict(Q=Q.tolist(), center=center.tolist(), X=geo["X"] / 1000, Y=geo["Y"] / 1000, H=geo["H"] / 1000),
)
with open(RESULT / "meshes.tsv", "w") as out:
    for p in u.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        material = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
        mesh = UsdGeom.Mesh(p)
        v = np.asarray(mesh.GetPointsAttr().Get()) @ xf(p)[:3, :3].T + xf(p)[:3, 3]
        print(
            p.GetPath(),
            mesh.ComputeVisibility(),
            mesh.ComputePurpose(),
            material.GetPath() if material else "-",
            len(v),
            np.round(v.min(0), 4),
            np.round(v.max(0), 4),
            sep="\t",
            file=out,
        )
print("Robot", len(arm["attachments"]))
for f in ["curves.json", "rgb.cpp", "response.py", "camera-model.json"]:
    shutil.copy2(USD / f, ART / f)
