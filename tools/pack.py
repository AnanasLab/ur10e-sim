"""Visual assets from the unmodified USD. Preserve indexed UV seams and polygons."""

from sorbonne.model import *
from pxr import Usd, UsdGeom, UsdShade
import mapbox_earcut as ear
import pickle

u = Usd.Stage.Open(str(USD / "PhysicalChess.usdc"))
cache = UsdGeom.XformCache()


def xf(p):
    return np.array(cache.GetLocalToWorldTransform(p)).T.copy()


base = objects(Config(chess=True), {})


def triangle_data(mesh):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    offsets = np.cumsum(counts) - counts
    triangles = [
        np.stack(
            (
                offsets[(counts > k + 1) & (counts <= 4)],
                offsets[(counts > k + 1) & (counts <= 4)] + k,
                offsets[(counts > k + 1) & (counts <= 4)] + k + 1,
            ),
            1,
        )
        for k in (1, 2)
    ]
    pts = np.asarray(mesh.GetPointsAttr().Get())
    for i in np.flatnonzero(counts > 4):
        ids = np.arange(offsets[i], offsets[i] + counts[i])
        v = pts[indices[ids]].astype("d")
        A = np.linalg.svd(v - v.mean(0), full_matrices=False)[2][:2].T
        p = (v - v.mean(0)) @ A
        f = ear.triangulate_float64(p, np.array([len(ids)], np.uint32)).reshape(-1, 3)
        if (p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)).sum() < 0:
            f = f[:, ::-1]
        triangles.append(ids[f])
    corners = np.concatenate(triangles)
    point_ids = indices[corners]
    points = pts[point_ids]
    n = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals = np.broadcast_to(
        n[:, None, :] / np.maximum(np.linalg.norm(n, axis=1)[:, None, None], 1e-12), points.shape
    )
    val = mesh.GetNormalsAttr().Get()
    interp = mesh.GetNormalsInterpolation()
    if val and interp in ("vertex", "varying", "faceVarying"):
        normals = np.asarray(val)[corners if interp == "faceVarying" else point_ids]
    uv = np.zeros((*points.shape[:2], 2), np.float32)
    for pv in UsdGeom.PrimvarsAPI(mesh).GetPrimvars():
        if str(pv.GetTypeName()) not in ("texCoord2f[]", "float2[]"):
            continue
        val = pv.ComputeFlattened()
        if val and pv.GetInterpolation() in ("vertex", "varying", "faceVarying"):
            uv = np.asarray(val)[corners if pv.GetInterpolation() == "faceVarying" else point_ids]
            break
    return np.concatenate([points, normals, uv], 2).astype("f4").reshape(-1, 8)


records = []
for p in u.Traverse():
    if not p.IsA(UsdGeom.Mesh):
        continue
    mesh = UsdGeom.Mesh(p)
    if mesh.ComputeVisibility() == "invisible" or mesh.ComputePurpose() not in ("render", "default"):
        continue
    path = str(p.GetPath())
    sp = path.split("/")
    T = xf(p)
    owner = ""
    if sp[2] == "UR10e":
        owner = sp[3]
        T = np.linalg.inv(xf(u.GetPrimAtPath("/World/UR10e/" + owner))) @ T
    elif sp[2] == "RecordedSet":
        owner = (
            "piece_" + sp[3].split("_")[1]
            if sp[3].startswith("Piece_")
            else "board"
            if "Chessboard" in path
            else "clock"
        )
        T = np.linalg.inv(base[owner]["pose"]) @ T
    data = triangle_data(mesh)
    data[:, :3] = data[:, :3] @ T[:3, :3].T + T[:3, 3]
    data[:, 3:6] = data[:, 3:6] @ np.linalg.inv(T[:3, :3])
    data[:, 3:6] /= np.maximum(1e-10, np.linalg.norm(data[:, 3:6], axis=1)[:, None])
    material = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
    colors = mesh.GetDisplayColorAttr().Get()
    diffuse = tuple(colors[0]) if colors else (0.25, 0.26, 0.27)
    matname = "unknown"
    tex = None
    rough = 0.5
    metal = 0.0
    if material:
        matname = material.GetPrim().GetName()
        shader = material.ComputeSurfaceSource()[0]
        if shader:
            for name in ["diffuseColor", "emissiveColor"]:
                a = shader.GetInput(name)
                if not a:
                    continue
                if name == "diffuseColor" and a.Get() is not None:
                    diffuse = tuple(a.Get())
                conn = a.GetConnectedSource()
                if conn:
                    asset = UsdShade.Shader(conn[0].GetPrim()).GetInput("file")
                    if asset and asset.Get():
                        tex = Path(asset.Get().resolvedPath).name
            rough = shader.GetInput("roughness").Get() if shader.GetInput("roughness") else 0.5
            metal = shader.GetInput("metallic").Get() if shader.GetInput("metallic") else 0
    if "led" in sp[3].lower():
        matname = "strip"
    records.append(
        dict(
            path=path,
            owner=owner,
            data=data,
            diffuse=diffuse,
            rough=rough,
            metal=metal,
            material=matname,
            tex=tex,
        )
    )
    if tex or matname == "board":
        print(path, owner, tex, np.round(data[:, 6:].min(0), 3), np.round(data[:, 6:].max(0), 3))
print(len(records), sum(len(r["data"]) for r in records))
with open(ART / "visual.pkl", "wb") as f:
    pickle.dump(records, f, protocol=5)
