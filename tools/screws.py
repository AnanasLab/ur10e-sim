"""Visible inner fastener heads. Match the archive's anchors with the independent inner faces."""

from sorbonne.cycles import plain
import sys
from tools.plate import *
from functools import lru_cache
import re


def props():
    with (ART / "visual.pkl").open("rb") as f:
        import pickle

        return pickle.load(f)


def frame(w):
    sign = dict(near=[1.0, 0.0], far=[-1.0, 0.0], robot=[0.0, -1.0], outside=[0.0, 1.0])[w]
    Q = np.array(TABLE["Q"])
    key = ("guard_" if w in ("near", "far") else "Clear_span_") + w
    n = Q @ np.r_[np.array(sign) * np.sqrt(35) / 6, 1.0 / 6]
    v = np.vstack([g["vertices"] for g in STAND[key]])
    d = max(v @ n)
    z = Q[:, 2]
    u = z - n * (z @ n)
    u /= np.linalg.norm(u)
    t = np.cross(u, n)
    return t, u, n, d


def short():
    for r in props():
        k = Path(r["path"]).name
        m = re.fullmatch(r"holder_(near|far)_(\d+)_screw_0_(\d+)", k)
        if not m:
            continue
        side, i, row = m.groups()
        t, u, n, d = frame(side)
        a = r["data"][:, :3]
        mid = (a.min(0).astype(float) + a.max(0)) * 0.5
        p = mid + n * (d - mid @ n)
        yield dict(
            key=k,
            side=side,
            bracket=int(i),
            pos=p,
            t=t,
            u=u,
            n=n,
            row=row,
            z=(p - TABLE["center"]) @ np.array(TABLE["Q"])[:, 2],
        )


def all_caps():
    for a in short():
        yield a
    for r in props():
        if not Path(r["path"]).name.startswith("Cylinder") or r["material"] != "Fasteners":
            continue
        a = r["data"][:, :3]
        c = (a.min(0).astype(float) + a.max(0)) * 0.5
        for side in ("near", "far", "robot", "outside"):
            t, u, n, d = frame(side)
            if abs(d - c @ n) < 0.001 and np.ptp(a @ n) < 0.0025:
                yield dict(key=Path(r["path"]).name, side=side, pos=c, t=t, u=u, n=n)
                break


def review():
    samples = list(short())
    dst = RESULT / "cap-test"
    dst.mkdir(exist_ok=True, parents=True)
    by = {}
    for k in C:
        rgb = real(k).copy()
        idx = 0
        for s in samples:
            a, b = project(k, I, s["pos"])
            if not (0 < a < rgb.shape[1] and 0 < b < rgb.shape[0]):
                continue
            u, v = round(a), round(b)
            if k == "wrist":
                print(k, s["key"], u, v, round(1000 * s["z"], 1))
            cv.circle(rgb, (u, v), max(6, round(rgb.shape[1] / 110)), (235, 107, 69), 1, cv.LINE_AA)
            idx += 1
        by[k] = idx
        put(dst / (k + ".jpg"), rgb, 98)
        if k == "wrist":
            put(dst / "wrist-sides.jpg", np.hstack([rgb[:, :190], rgb[:, -190:]]))
    print(len(samples), len(list(all_caps())), by)
    write(dst / "marks.json", plain(samples))


if __name__ == "__main__" and "--review" in sys.argv:
    review()


def screws():
    """Reseat copies of an existing head. Preserve cutouts, measured corners and outer metal."""
    z = [r for r in props() if "/Zinc_screw_head" in r["path"] and r["material"] == "Fasteners"]
    assert len(z) == 24
    old = []
    for r in z:
        a = r["data"][:, :3].astype(float)
        # Repeated vertices are not area weights. Use the original circular rim.
        hull = np.unique(a, axis=0)
        origin = (hull.min(0) + hull.max(0)) / 2
        side = "robot" if origin[1] > -0.77 else "outside"
        t, u, n, d = frame(side)
        axis = np.linalg.svd(hull - hull.mean(0))[2][-1]
        axis *= np.sign(axis @ n)
        b = hull - hull.mean(0)
        height = b @ axis
        top = height.max()
        r0 = height < height.min() + 1.0e-5
        r1 = height > top - 1.0e-5
        plane = hull - hull.mean(0)
        plane -= (plane @ axis)[:, None] * axis
        radius = np.linalg.norm(plane, axis=1)
        ring = hull[radius > 0.0046]
        center = ring.mean(0)
        # Orient the hexagonal recess towards the work area.
        cap = r["data"].copy().astype(float)
        radial = cap[:, :3] - center
        depth = radial @ axis
        rad = np.linalg.norm(radial - depth[:, None] * axis, axis=1)
        socket = rad < 0.0044
        if not np.any(socket):
            raise AssertionError(r["path"])
        if np.mean(depth[socket]) < 0.5 * (depth.max() + depth.min()):
            axis *= -1
        horizontal = t - axis * (t @ axis)
        horizontal /= np.linalg.norm(horizontal)
        axes = np.column_stack([horizontal, np.cross(axis, horizontal), axis])
        cap[:, :3] = radial @ axes
        cap[:, 2] += -cap[:, 2].min() - 0.00012
        cap[:, 3:6] = cap[:, 3:6] @ axes
        p = center + n * (d - center @ n)
        old.append(
            dict(
                key=r["path"],
                side=side,
                pos=p,
                t=t,
                u=u,
                n=n,
                source=center,
                source_offset_mm=(center @ n - d) * 1000,
            )
        )
    assert np.ptp(cap[:, 2]) < 0.000703
    points = old + list(short())
    dst = RESULT / "cap-test"
    dst.mkdir(exist_ok=True, parents=True)
    meshes = []
    for p in points:
        r = cap.copy()
        q = np.stack([p["t"], p["u"], p["n"]])
        r[:, :3] = r[:, :3] @ q + p["pos"]
        r[:, 3:6] = r[:, 3:6] @ q
        off = (r[:, :3] - p["pos"]) @ p["n"]
        p["offset_mm"] = [off.min() * 1000, off.max() * 1000]
        meshes.append(r)
    assert len(points) == 36
    write(dst / "fitted.json", plain(points))
    np.save(ART / "heads.npy", np.concatenate(meshes).astype("f"), allow_pickle=False)
    print(
        "Projected",
        len(points),
        "depth range mm",
        np.round(np.percentile([r["source_offset_mm"] for r in old], [0, 50, 100]), 3),
        np.round(p["offset_mm"], 3),
    )


if __name__ == "__main__":
    screws()
