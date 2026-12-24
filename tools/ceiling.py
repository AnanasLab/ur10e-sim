"""Reverse project real acrylic highlights, excluding boards and obstacles. No image texture is retained in simulation."""

from tools.masks import *
from tools.plate import *

D = RESULT / "fit/ceiling"


def mirrored(k, m, T):
    y, x = np.nonzero(cv.erode((m == 5).astype("u1"), np.ones((7, 7), "u1")))
    r = RIG[k]
    v = cv.undistortPoints(
        np.c_[x, y].astype(float).reshape(-1, 1, 2), np.array(r["K"]), np.array(r["D"])
    )[:, 0]
    A = T[:3, 3]
    d = np.column_stack([v, np.ones(len(v))]) @ T[:3, :3].T
    n = np.array(TABLE["Q"])[:, 2]
    p = np.array(TABLE["center"])
    ix = (p - A) @ n / (d @ n)
    start = A + ix[:, None] * d
    bounce = d - 2.0 * (d @ n)[:, None] * n
    return y, x, start, bounce


def map_light(q, k, rs):
    if (MASKS / q["id"] / "geom.json").exists():
        m = load(q["id"], k)[0]
    else:
        m = mask(q, rs, k)[0]
    a = img(q["folder"] / (k + ".png"))
    y, x, S, R = mirrored(k, m, q["cams"][k])
    val = a[y, x].mean(1)
    # Reject known LED highlights for motion estimates. Only on the training clip.
    if q["led"]:
        from sorbonne.light import light

        for j, (u, v, z, h) in enumerate(light()["ledPoints"]):
            T = np.array([u, v, z]) - S
            axis = 2 if j == 0 else 0
            t = T[:, axis] / R[:, axis]
            A = T - t[:, None] * R
            valid = (t > 0) & (abs(A[:, 2 - axis]) < 0.5 * h + 0.04) & (np.abs(A[:, 1]) < 0.025)
            val[valid] = np.nan
    return np.c_[S, R, val].astype("f")


def sample(data, z):
    a, d = data[:, :3], data[:, 3:6]
    return a[:, :2] + d[:, :2] * ((z - a[:, 2]) / d[:, 2])[:, None]


def plot(data, z, w=800, h=520, b=105):
    U = sample(data, z)
    x, y = np.int32((U - [-w / (2 * b), 1.6]) * [b, -b]).T
    v = data[:, -1]
    authorized = (x >= 0) & (x < w) & (y >= 0) & (y < h) & np.isfinite(v)
    index = x[authorized] + w * y[authorized]
    value = v[authorized]
    hist = lambda g: cv.GaussianBlur(
        np.bincount(index, g, minlength=w * h).reshape(h, w).astype("f"), (3, 3), 0.62
    )
    n = hist(None)
    f = hist(value)
    a = np.uint8(np.clip(f / np.maximum(n, 0.01), 0, 255))
    rgb = np.tile(a[..., None], (1, 1, 3))
    rgb[n < 0.04] = [14, 21, 30]
    for i in np.arange(-3, 4, 0.5):
        xp = int(w * 0.5 + i * b)
        rgb[:, xp, 2] = np.maximum(rgb[:, xp, 2], 89)
        cv.putText(rgb, str(i), (xp + 1, h - 8), 0, 0.35, (220, 220, 220), 1, cv.LINE_AA)
    for i in np.arange(1, -3.5, -0.5):
        yp = int((1.6 - i) * b)
        rgb[yp, :, 2] = np.maximum(rgb[yp, :, 2], 89)
        cv.putText(rgb, str(i), (3, yp - 2), 0, 0.35, (220, 220, 220), 1, cv.LINE_AA)
    return rgb


def execute():
    D.mkdir(parents=True, exist_ok=True)
    ref = {}
    moving = {}
    q0 = public(next(q for q in shots() if q[0] == "000622"))
    rs = list(records(Config(chess=True), q0["specs"]))
    for s in shots("002259"):
        if s[0] not in ("000622", "002259") and not s[0].startswith("move-"):
            continue
        q = public(s)
        for k in C[:2] if q["id"].startswith("move-") else C:
            t = map_light(q, k, rs)
            r = moving if q["id"].startswith("move-") else ref
            r[q["id"] + "-" + k] = t
    np.savez(D / "rays.npz", **ref, **moving)
    for label, r in [("static", ref), ("moving", moving)]:
        keys = (
            ["wrist", "shoulder_down", "left", "right"]
            if label == "static"
            else ["wrist", "shoulder_down"]
        )
        for k in keys:
            t = np.concatenate([a for name, a in r.items() if name.endswith(k)])
            put(D / (label + "-" + k + ".png"), plot(t, 2.18))
            p = sample(t, 2.18)
            for x1, x2 in [(-3.6, -1.0), (-1.0, 1.0), (1.0, 3.6)]:
                sel = (t[:, 6] > 169) & (p[:, 0] > x1) & (p[:, 0] < x2)
                if np.count_nonzero(sel) > 200:
                    print(
                        label, k, np.count_nonzero(sel), np.percentile(p[sel], [3, 97], axis=0).round(3)
                    )


if __name__ == "__main__":
    execute()
