"""Run via Isaac's python.sh. Keep the 96 original vertices and test alternate local scales."""

from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "multi_gpu": False,
        "disable_viewport_updates": True,
        "enable_crashreporter": False,
    }
)
from sorbonne.physx import *
from tests.plane_grid import witnesses
from sorbonne.cycles import plain
from scipy.spatial import ConvexHull

D = RESULT / "plate-cook"
D.mkdir(exist_ok=True, parents=True)
print("schema", X.PhysxConvexHullCollisionAPI.GetSchemaAttributeNames(), flush=True)


def conditions(k, g, t, u, r):
    v = np.asarray(g["vertices"])
    normal = 2 if k == "working_surface" else 0
    l = table_pose()[:3, :3]
    if normal == 0:
        l = l @ R.from_euler("y", np.arcsin(1 / 6) * (1 if k == "guard_far" else -1)).as_matrix()
    c = v.mean(axis=0)
    w = (v - c) @ l
    scale = np.array([float(u)] * 3)
    scale[normal] *= t
    if r:
        # Start with exactly the two principal supporting faces.
        a = w[:, normal]
        indices = np.where((a < a.min() + 1.0e-6) | (a > a.max() - 1.0e-6))[0]
        assert len(indices) == 8, (k, indices)
        while len(indices) < r:
            hull = ConvexHull(w[indices])
            pl = hull.equations
            error = np.max(w @ pl[:, :3].T + pl[:, 3], axis=1)
            indices = np.append(indices, np.argmax(error))
        w = w[indices]
        f = ConvexHull(w).simplices.copy()
        p = w[f]
        ix = (
            np.sum(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * (p[:, 0] - w.mean(axis=0)), axis=1)
            < 0
        )
        f[ix] = f[ix, ::-1]
    else:
        f = g["faces"]
    return dict(g, vertices=w * scale, faces=f, p=c, q=R.from_matrix(l).as_quat()), 1 / scale


class Study(Physics):
    def geom(self, path, g):
        k = path.split("/")[3]
        if k not in PLATES:
            return super().geom(path, g)
        if self.trial[0]:
            h, extra = conditions(k, g, *self.trial)
        else:
            h, extra = g, np.ones(3)
        p = UsdGeom.Mesh.Define(self.stage, path)
        p.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(h["vertices"], "f")))
        p.CreateFaceVertexCountsAttr([3] * len(h["faces"]))
        p.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(h["faces"], "i").ravel()))
        p.CreateSubdivisionSchemeAttr("none")
        p.AddTransformOp().Set(xf(shape_pose(h)))
        p.AddScaleOp().Set(Gf.Vec3f(*extra.tolist()))
        prim = p.GetPrim()
        P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
            "none" if self.trial[0] < 0 else "convexHull"
        )
        P.CollisionAPI.Apply(prim)
        x = X.PhysxCollisionAPI.Apply(prim)
        x.CreateContactOffsetAttr(0.00008)
        x.CreateRestOffsetAttr(0.0)
        bind = UsdShade.MaterialBindingAPI.Apply(prim)
        bind.Bind(self.material, materialPurpose="physics")


def compare(phy, seq, radius, overlap):
    balls = []
    for j, (k, p, n) in enumerate(seq):
        balls.append(sphere("r" + str(j), p + n * (radius - overlap), radius=radius, mass=0.0005))
    phy.reset(objects(phy.cfg, {"objects": balls}), {})
    info = phy.advance(1, None)
    data = []
    for j, (k, p, n) in enumerate(seq):
        name = "r" + str(j)
        hits = [h for h in info["contacts"] if {h["a"], h["b"]} == {name, k}]
        h = min(hits, key=lambda d: d["separation"], default=None)
        data.append(
            dict(
                key=k,
                id=j,
                hit=len(hits),
                dev_mm=(h["separation"] + overlap) * 1000.0 if h else None,
                normal=h["normal"] @ n * (1 if h["b"] == name else -1) if h else None,
            )
        )
    return data


try:
    seq = [(k, p, n) for k, p, n, *_ in witnesses() if k in PLATES]
    inner = [x for x in seq if x[0] != "working_surface"]
    study = Study(Config(engine="isaac", robot=False, cameras=(), hz=240))
    grid = (
        [(0, 1, 0), (1, 1, 0), (0.5, 1, 0)]
        + [(s, u, 0) for u in (1, 5, 50) for s in (2, 4, 8, 16, 32, 64, 100, 150)]
        + [(1, u, 0) for u in (10, 100, 1000, 10000)]
        + [(s, 1, r) for s in (1, 16) for r in (8, 12, 16, 24, 32, 36, 48, 64)]
    )
    rows = []
    for opt in grid:
        study.trial = opt
        row = dict(
            trial=opt,
            data=compare(study, seq, 0.004, 0.00065),
            inner=compare(study, inner, 0.0009, 0.00114),
        )
        errs = lambda k: [
            abs(v["dev_mm"]) if v["hit"] and v["normal"] > 0.95 else 10
            for v in row["data"] + row["inner"]
            if v["key"] == k
        ]
        row["maximum_mm"] = [max(errs(k)) for k in sorted(PLATES)]
        print("result", opt, np.round(row["maximum_mm"], 6), flush=True)
        rows.append(row)
        write(D / "variants.json", plain(rows))
    study.close()
finally:
    app.close(wait_for_replicator=False)
