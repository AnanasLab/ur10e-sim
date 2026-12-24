"""Generate two fixed states from the measured LEAP body and moving-cap hulls, in metres."""

from sorbonne.paths import *
import numpy as np
from xml.etree import ElementTree as ET
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

src = CHESS / "variable/v2/leap"
out = ART / "leap"


def reduce_shape(name, points, limit=60):
    # Inscribed convex simplification, never filling the slot in the housing.
    # Preserve the physical axes and both endpoints of the LCD-side button support.
    points = np.unique(np.round(points, 9), axis=0)
    dirs = np.array(np.meshgrid(*[[-1.0, 0.0, 1.0]] * 3)).reshape(3, -1).T
    dirs = dirs[np.linalg.norm(dirs, axis=1) > 0]
    idx = np.unique(np.argmax(points @ dirs.T, axis=0))
    while True:
        v = points[idx]
        hull = ConvexHull(v)
        dev = np.max(points @ hull.equations[:, :3].T + hull.equations[:, 3], axis=1)
        if len(idx) >= limit or dev.max() < 0.000015:
            break
        idx = np.r_[idx, np.argmax(dev)]
    # Orient every triangle outwards and discard redundant points on flat faces.
    v = v[hull.vertices]
    h = ConvexHull(v)
    f = h.simplices.copy()
    p = v[f]
    flip = np.sum(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * (p[:, 0] - v.mean(axis=0)), 1) < 0
    f[flip] = f[flip, ::-1]
    diag = dict(
        mesh=name,
        original=len(points),
        kept=len(v),
        volume_fraction=float(h.volume / ConvexHull(points).volume),
        largest_outside_plane_mm=float(dev.max() * 1e3),
    )
    return dict(vertices=v.tolist(), faces=f.tolist(), label=name), diag


def build():
    out.mkdir(exist_ok=True, parents=True)
    root = ET.parse(src / "clock.xml")
    data = {
        m.get("name"): np.fromstring(m.get("vertex"), sep=" ").reshape(-1, 3)
        for m in root.findall("asset/mesh")
        if m.get("vertex")
    }
    body = root.find("worldbody/body")
    rocker = body.find("body")
    pivot = np.fromstring(rocker.get("pos"), sep=" ")
    stops = np.fromstring(rocker.find("joint").get("range"), sep=" ")
    assert np.allclose(stops, [-0.0751, 0.0751])
    paddle = []
    case = []
    metrics = []
    lid = trimesh.load(src / "lid.stl", force="mesh")

    def clip(part, axis, x, sign):
        n = np.eye(3)[axis]
        return part.slice_plane(plane_origin=n * x, plane_normal=n * sign, cap=False)

    for part in root.findall("worldbody//geom"):
        k = part.get("mesh")
        if k not in data:
            continue
        if k == "bottom":
            # Split the outside contour into four sectors so that the rounded
            # corners of the broad bottom receive the same detail as the rocker.
            from scipy.spatial import HalfspaceIntersection

            eq = ConvexHull(data[k]).equations
            for j, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
                planes = np.vstack([eq, [sx, 0, 0, 0], [0, sy, 0, 0]])
                interior = np.array([-0.018 * sx, -0.012 * sy, 0.013])
                vertices = HalfspaceIntersection(planes, interior).intersections
                row, score = reduce_shape("bottom_" + str(j), vertices)
                case.append(row)
                metrics.append(score)
            continue
        if k in ("wall1", "wall2", "wall3", "wall4"):
            # Clip the raised rim directly from the visual STL. A single
            # convex hull bridges the step down to the adjacent deck by 2 mm.
            sign = -1.0 if k in ("wall1", "wall3") else 1.0
            high = clip(lid, 2, 0.0387 if k == "wall1" else 0.04203, 1.0)
            if k in ("wall3", "wall4"):
                high = clip(high, 0, sign * 0.048, sign)
                high = clip(clip(high, 1, 0.00815, 1.0), 1, 0.03985, -1.0)
            elif k == "wall1":
                high = clip(clip(high, 1, 0.00815, -1.0), 1, 0.0029, 1.0)
                high = clip(clip(high, 0, 0.0575, -1.0), 0, -0.0575, 1.0)
            else:
                high = clip(high, 1, 0.03985, 1.0)
            v = high.vertices
            if k == "wall1":
                v = v[(v[:, 2] > 0.0403) | (v[:, 1] < 0.0045)]
            low = np.array(data[k], copy=True)
            if k == "wall1":
                ceiling = 0.0379 + 0.32 * low[:, 1]
            else:
                ceiling = 0.042
            low[:, 2] = np.minimum(low[:, 2], ceiling)
            # Extend the lip into the main body to avoid a microscopic gap.
            pad = v.copy()
            pad[:, 2] = 0.0375 if k == "wall1" else 0.0414
            row, score = reduce_shape(k + "_rim", np.vstack([v, pad]))
            case.append(row)
            metrics.append(score)
            data[k] = low
        row, score = reduce_shape(k, data[k])
        metrics.append(score)
        (paddle if k.startswith("pad") else case).append(row)
    assert len(case) == 13 and len(paddle) == 8
    for j, key in enumerate(body.findall('geom[@mesh="key"]')):
        verts = trimesh.load(src / "key.stl", force="mesh").vertices
        v = Rotation.from_euler("xyz", np.fromstring(key.get("euler"), sep=" ")).apply(
            verts
        ) + np.fromstring(key.get("pos"), sep=" ")
        row, score = reduce_shape("button_" + str(j), v)
        case.append(row)
        metrics.append(score)
    # Keep the original API clock body frame, 20 mm above its placement plane.
    states = {}
    for side, theta in [("left", stops[1]), ("right", stops[0])]:
        offset = np.array([0.0, 0.0, -0.02])
        states[side] = [dict(r, p=offset.tolist()) for r in case] + [
            dict(r, p=(pivot + offset).tolist(), q=Rotation.from_euler("y", theta).as_quat().tolist())
            for r in paddle
        ]
    write(out / "collisions.json", states)
    write(out / "hulls.json", metrics)
    for row in metrics:
        print(
            row["mesh"],
            row["kept"],
            round(row["largest_outside_plane_mm"], 4),
            round(row["volume_fraction"], 5),
        )


if __name__ == "__main__":
    build()
