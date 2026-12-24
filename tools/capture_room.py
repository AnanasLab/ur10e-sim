"""One static surface mesh from the measured 3DGS radiance field, never from test images."""

from tools import room
from tools.surfaces import *
from sorbonne import native, gl
from pathlib import Path
import pickle
from scipy.ndimage import binary_fill_holes, median_filter

D = F / "surfaces" / "capture"


def coarse(x):
    return (
        (x[..., 0] > -0.708)
        & (x[..., 0] < -0.131)
        & (x[..., 1] > -1.304)
        & (x[..., 1] < -1.142)
        & (x[..., 2] > -0.187)
        & (x[..., 2] < 0.252)
    )


def unproject(z, T, K):
    v, u = np.indices(z.shape)
    p = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(K).T
    return (p * z[:, :, None]) @ T[:3, :3].T + T[:3, 3]


@lru_cache(None)
def original(name):
    return read_view(name)


read_view = room.view


def refine(name):
    c, z, ok, T, K = original(name)
    if name != "shoulder_down":
        return c, z, ok, T, K
    P = unproject(z, T, K)
    t = coarse(P) & ok
    y, x = np.where(t)
    # Regularise only the noisy edge of the display in the oblique depth
    # estimate. Preserve the robust measured surface relief in the interior.
    r = cv.morphologyEx(t.astype("u1"), cv.MORPH_CLOSE, np.ones((25, 19), "u1")).astype(bool)
    n, m, b, _ = cv.connectedComponentsWithStats(r.astype("u1"))
    display = m == 1 + np.argmax(b[1:, -1])
    v, u = np.where(display)
    Z = z.copy()
    local = Z[v.min() : v.max() + 1, u.min() : u.max() + 1]
    sel = display[v.min() : v.max() + 1, u.min() : u.max() + 1]
    detect = t[v.min() : v.max() + 1, u.min() : u.max() + 1]
    local[sel & ~detect] = np.median(local[sel & detect])
    sm = cv.medianBlur(local, 5)
    guided = cv.bilateralFilter(sm, 11, 0.036, 12)
    local[sel] = guided[sel]
    return c, Z, ok, T, K


def reconcile(center, tests):
    if not tests:
        return np.zeros(len(center), bool)
    # A triangle may fill a hole from another angle. Reject it in front of a
    # stronger measured surface or within depth noise of that surface.
    mask = np.zeros(len(center), bool)
    for z, o, T, K in tests:
        a = (center - T[:3, 3]) @ T[:3, :3]
        px = a @ K.T
        ix = px[:, 2] > 0.18
        uv = px[:, :2] / np.maximum(0.05, px[:, 2:3])
        u, v = (uv + 0.5).astype("i").T
        h, w = z.shape
        ix &= (u > 1) & (u < w - 2) & (v > 1) & (v < h - 2)
        mask[ix] |= o[v[ix], u[ix]] & (a[ix, 2] < z[v[ix], u[ix]] + 0.055 + 0.08 * a[ix, 2])
    return mask


def reconstruct(tag):
    room.RS = D / tag
    room.RS.mkdir(exist_ok=True, parents=True)
    tests = []
    meshes = []
    fast = tag.startswith("early")
    fine = tag.startswith("dense")
    room.view = original if fast else refine
    if not fast:
        room.occluded = reconcile
    pitch = [6, 4, 4] if not fine else [4, 3, 3]
    for name, p in zip(
        ["shoulder_down", "left", "right", "origin_x-", "origin_y-", "origin_x+", "origin_y+"],
        pitch + [10, 10, 11, 11],
    ):
        if name.startswith("origin") and tag.endswith("-3"):
            break
        v = room.triangles(name, p, tests, 0.104 if not fine else 0.079)
        a = v["data"].reshape(-1, 3, 8)
        x = a[:, :, :3].mean(1)
        if name != "shoulder_down":
            a = a[~coarse(x)]
        if len(a):
            meshes.append(dict(v, data=a.reshape(-1, 8)))
    return meshes


def build(tags):
    D.mkdir(exist_ok=True, parents=True)
    for k in tags:
        vs = reconstruct(k)
        stats = {v["material"]: len(v["data"]) // 3 for v in vs}
        with (D / k / "proxy.pkl").open("wb") as f:
            pickle.dump(vs, f, protocol=5)
        write(D / k / "mesh.json", stats)
        print(k, sum(stats.values()), flush=True)


def load_mesh(tag):
    if tag == "original":
        return list(native.room_meshes())
    with (D / tag / "proxy.pkl").open("rb") as f:
        vs = pickle.load(f)
    return [dict(v, tex=str(D / tag / Path(v["tex"]).name)) for v in vs]


def compare(tags, engines=("mj", "fast")):
    loader = native.room_meshes
    summary = []
    for mode in engines:
        train = [Regions(mode, bool(v)) for v in range(2)]
        for tag in tags:
            vs = load_mesh(tag)
            gl.room_meshes = native.room_meshes = lambda: iter(vs)
            stats = []
            try:
                for s in train:
                    cfg = Config(chess=True, quality=mode, led=s.led)
                    r = (native.Native if mode == "mj" else gl.Raster)(cfg, mode, cfg.led)
                    q = s.q
                    try:
                        r.reset(q["specs"])
                        x, _ = r.capture(q["links"], q["cams"], q["specs"])
                        score = s.score(x)
                        stats.append(score)
                        values = score["avg"]
                        for k in C[1:]:
                            out = convert(mode, s.led, k)(x[k], None)
                            put(D / tag / f"{mode}-{int(s.led)}-{k}.jpg", out, 97)
                        print(
                            tag,
                            mode,
                            s.led,
                            np.round([values[n] for n in ("room", "noise", "base", "walls")], 2),
                            flush=True,
                        )
                    finally:
                        r.close()
            finally:
                native.room_meshes = gl.room_meshes = loader
            summary.append(
                dict(
                    mode=mode,
                    tag=tag,
                    off=stats[0],
                    on=stats[1],
                    avg=merge(stats[0]["avg"], stats[1]["avg"]),
                )
            )
            write(D / "quality.json", plain(summary))
    for k in ("left", "right", "shoulder_down"):
        labels = []
        tiles = []
        crop = np.s_[:450, 805:1830] if k == "shoulder_down" else np.s_[:255, :]
        for tag in tags:
            for mode in engines:
                tiles.append(img(D / tag / f"{mode}-1-{k}.jpg")[crop])
                labels.append(tag + " " + mode)
        montage(
            tiles, labels, D / (k + ".jpg"), len(engines), 231, 524 if k == "shoulder_down" else 555
        )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2:])
    else:
        compare(sys.argv[2:])
