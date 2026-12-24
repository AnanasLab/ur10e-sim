"""Calibrate finite luminaires against moving and static plate samples.
Identical BRDF for 8x4 and 8x8, light switches only. No spatial map is used in the BRDF.
"""

from tools.specular import *
from tools.grade import valid as cell_train, black as cell_dark
from tools.lighting import P as Pgrid
from scipy.special import erf
from scipy.optimize import least_squares
from copy import deepcopy

Q = F / "brdf"
Q.mkdir(exist_ok=True)


def rays(points, N, eye, z=2.18):
    V = points - eye
    d = V - 2.0 * (V @ N)[..., None] * N
    t = (z - points[..., 2]) / d[..., 2]
    h = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return points + t[..., None] * d, np.linalg.norm(d, axis=-1) * t, h[..., 2]


def photometry():
    px, ok = maps()
    pix = sample(px, "real") @ np.array([0.299, 0.587, 0.114])
    points = X[dark, 4] @ B[:3, :3].T + B[:3, 3]
    motion_T = np.array([row["camera"] for row in frames])
    hit, dist, h = rays(points[None], B[:3, 2], motion_T[:, None, :3, 3])
    return hit, dist, h, np.clip(pix[:, dark] / 255.0, 0.05, 1.0) ** 2.12, ok[:, dark]


def rectangular(hit, dist, h, p):
    x, y, a, b, r, t, rotation, mix, fat = p
    u0 = hit[:, :, 0] - x
    v0 = hit[:, :, 1] - y
    u = u0 * np.cos(rotation) + v0 * np.sin(rotation)
    v = u0 * (-np.sin(rotation)) + v0 * np.cos(rotation)
    s = r * r * dist * 1.52

    def response(scale):
        fw = s * scale * np.sqrt(2.0)
        fh = fw * (1 + t * (1.0 / h - 1))
        return (
            0.25
            * (erf((u + 0.5 * a) / fw) - erf((u - 0.5 * a) / fw))
            * (erf((v + 0.5 * b) / fh) - erf((v - 0.5 * b) / fh))
        )

    return response(1.0) * (1 - mix) + response(fat) * mix


def surface():
    # The pitch is measured from the reference scene. Use the same inner 24 cells as the initial fit.
    k = "shoulder_down"
    world = Pgrid[cell_train & cell_dark] @ B0[:3, :3].T + B0[:3, 3]
    r = rays(world[None], B0[:3, 2], np.array(RIG[k]["T_reference"])[None, None, :3, 3])
    y = (
        cells(real(k), k)[2:6][cell_train & cell_dark] @ np.array([0.299, 0.587, 0.114]) / 255.0
    ) ** 2.12
    return *r, y[None], np.ones((1, len(y)), bool)


def normalized(luma, ok):
    center = np.sum(luma * ok, axis=1, keepdims=True) / ok.sum(1, keepdims=True)
    x = (luma - center) * ok
    variance = (x * x).sum(1, keepdims=True) / ok.sum(1, keepdims=True)
    return x / np.sqrt(variance + 0.00004)


def prototype(a):
    x, y, z, w, h, p = a["lights"][1]
    return np.array([x, y, w, h, a["rough"], 0.0, 0.0, 0.0, 2.0])


def optimize():
    data = photometry()
    extra = surface()
    x, y, z, lum, ok = data
    p = light("raster")
    seed = prototype(p)
    sigma = np.array([0.122, 0.18, 0.142, 0.248, 0.041, 0.44, 0.25, 0.24, 0.8])
    freq = np.array([m["q1_deg"] for m in frames])
    idx = np.where(train)[0]
    # Balanced angular coverage on the training half, subsample spatial records.
    picked = np.unique(np.hstack([idx[::4], idx[np.argsort(freq[idx])[::7]]]))

    def find(dual, balance=2.1, init=None):
        def residual(q):
            a = seed + q * sigma
            if not dual:
                a[5:] = seed[5:]
            h = rectangular(x[picked], y[picked], z[picked], a)
            dif = normalized(h, ok[picked]) - normalized(lum[picked], ok[picked])
            h8 = rectangular(*extra[:3], a)
            dif8 = normalized(h8, extra[4]) - normalized(extra[3], extra[4])
            return np.r_[dif.ravel() * 0.105, balance * dif8.ravel(), 0.16 * q]

        bounds = np.array(
            [
                [-0.47, -3.22, 0.25, 0.34, 0.13, -0.45, -0.53, 0.0, 1.15],
                [0.095, -2.62, 0.92, 1.18, 0.34, 1.75, 0.53, 0.74, 3.8],
            ]
        )
        start = (
            np.array([0.15, -0.75, 0.24, 0.25, 0.27, 0.25, 0.1, 0.76, 0.0]) if init is None else init
        )
        r = least_squares(
            residual, start, bounds=(bounds - seed) / sigma, loss="soft_l1", f_scale=0.046, max_nfev=135
        )
        a = seed + r.x * sigma
        if not dual:
            a[5:] = seed[5:]
        return a, float(r.cost)

    records = {}
    for name, pair in [
        ("v1", (seed, None)),
        ("rectangle", find(False)),
        ("dual", find(True)),
        ("oct", find(True, 4.7)),
        ("equal", find(True, 8.5)),
        ("fixed", find(False, 7.0)),
        ("alt", find(True, 4.0, np.array([0.44, 0.38, -0.55, -0.25, 0.25, 0.55, -0.2, 1.52, 0.1]))),
    ]:
        a, cost = pair
        d = rectangular(x, y, z, a)
        f = normalized(d, ok) - normalized(lum, ok)
        d8 = rectangular(*extra[:3], a)
        f8 = normalized(d8, extra[4]) - normalized(extra[3], extra[4])
        scores = dict(
            train_mean=float(abs(f[train]).mean()),
            training8=float(abs(f8).mean()),
            pred8=d8.round(4).ravel().tolist(),
            obs8=extra[3].round(4).ravel().tolist(),
        )
        records[name] = dict(params=a.tolist(), cost=cost, **scores)
        print(name, np.round(a, 4).tolist(), scores)
    write(Q / "optics.json", records)


if __name__ == "__main__":
    optimize()
