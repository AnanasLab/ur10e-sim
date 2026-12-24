import numpy as np, json, shapely as sh, collections, trimesh
from pathlib import Path as P
import mapbox_earcut as ear
from scipy.spatial import ConvexHull

root = P("source/mac/Documents/Codex/2026-12-09/new-chat-5")
atlas = root / "outputs/SceneAtlas"
geo = json.load(open(root / "work/rounded/model.json"))
Q = np.array(geo["Q"])
center = np.array(geo["center"]) / 1000


def obj(path):
    rows = path.read_text().splitlines()
    v = np.array([r.split()[1:4] for r in rows if r.startswith("v ")], float)
    f = [np.array(r.split()[1:], int) - 1 for r in rows if r.startswith("f ")]
    tris = []
    for idx in f:
        if len(idx) == 3:
            tris.append(idx)
            continue
        p = v[idx]
        p = (p - p.mean(0)) @ np.linalg.svd(p - p.mean(0), full_matrices=False)[2][:2].T
        t = ear.triangulate_float64(p, np.array([len(idx)], np.uint32)).reshape(-1, 3)
        tris.extend(idx[t])
    m = trimesh.Trimesh(v, tris, process=False)
    m.fix_normals(multibody=True)
    return m


def section(m, corner=False):
    v = (m.vertices - center) @ Q
    if corner:
        R = np.eye(3)
        R[0:2, 2] = np.sign(v.mean(0)[:2]) / np.sqrt(35)
    else:
        z = np.linalg.svd(v - v.mean(0), full_matrices=False)[2][-1]
        x = np.array([1.0, 0.0, 0.0])
        x -= z * z[0]
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z], 1)
    p = v @ np.linalg.inv(R).T
    lo, hi = p[:, 2].min(), p[:, 2].max()
    a = np.mean([lo, hi])
    seg = trimesh.intersections.mesh_plane(
        trimesh.Trimesh(p, m.faces, process=False), [0, 0, 1], [0, 0, a]
    )
    lines = sh.linestrings(np.round(seg[:, :, :2], 8))
    rings = sh.get_parts(sh.polygonize(lines))
    poly = max(rings, key=lambda r: r.area)
    return poly, R, lo, hi, len(rings)


if __name__ == "__main__":
    for f in [
        *sorted((atlas / "Colliders").glob("*.obj")),
        *sorted((atlas / "VisualCorners").glob("*.obj")),
    ]:
        m = obj(f)
        ratio = m.volume / m.convex_hull.volume
        if ratio < 0.9999 or f.stem.startswith(("guard", "Clear", "Printed", "working")):
            poly, R, lo, hi, n = section(m, "Printed" in f.stem)
            print(
                f.stem,
                len(m.vertices),
                round(ratio, 5),
                m.is_watertight,
                round(1000 * (hi - lo), 4),
                n,
                len(poly.interiors),
                len(poly.exterior.coords),
                np.round(poly.area * (hi - lo) / m.volume, 5),
                np.round(R[:, 2], 5),
            )
            if "Clear" in f.stem:
                print([np.round(np.array(r.bounds) * 1000, 1).tolist() for r in poly.interiors])
