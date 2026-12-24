"""Calibrate global camera curves. No piece IDs, image coordinates or real pixels in runtime."""

from tools.plate import *
from tools.lighting import valid, black
from scipy.optimize import lsq_linear
from sorbonne.render import CameraResponse
from functools import lru_cache
import sys

# Same regions as the pre-existing LightFit work, rescaled from 460x300.
FLOOR = dict(
    wrist=[(82, 77, 162, 200), (355, 90, 399, 185)],
    shoulder_down=[(64, 191, 144, 243), (342, 193, 388, 262)],
    left=[(168, 219, 302, 257)],
    right=[(135, 235, 254, 263)],
)
WALL = dict(
    wrist=[(6, 58, 40, 202), (423, 64, 454, 209)],
    shoulder_down=[(63, 116, 191, 154), (264, 124, 384, 160)],
    left=[(153, 81, 246, 97), (303, 161, 334, 198)],
    right=[(221, 74, 306, 99), (140, 122, 163, 149)],
)


def patches(a, k, areas):
    h, w = a.shape[:2]
    return np.vstack(
        [
            cv.resize(
                a[round(y * h / 300) : round(v * h / 300), round(x * w / 460) : round(u * w / 460)],
                (24, 14),
                interpolation=cv.INTER_AREA,
            ).reshape(-1, 3)
            for x, y, u, v in areas[k]
        ]
    )


def lab(a):
    return cv.cvtColor((a.reshape(-1, 1, 3) / 255.0).astype("f"), cv.COLOR_RGB2LAB)[:, 0]


def mae(a, b):
    return float(np.mean(np.abs(a.astype("f") - b.astype("f"))))


def de(a, b):
    return float(np.mean(np.linalg.norm(lab(a) - lab(b), axis=1)))


@lru_cache(None)
def warp(k):
    f = CameraResponse(k)
    f.lut = np.repeat(np.arange(256, dtype="u1")[:, None], 3, 1)
    return f


def lens(a, k):
    w, h = RIG[k]["size"]
    if (w, h) != a.shape[1::-1]:
        a = cv.resize(a, (w, h), interpolation=cv.INTER_LINEAR)
    return warp(k)(a, None)


@lru_cache(None)
def silhouettes():
    from sorbonne.visual import records
    from scipy.spatial import ConvexHull

    c = Config(chess=True)
    s = objects(c, {})
    pts = {}
    for r in records(c, s):
        if r["owner"].startswith("piece_"):
            pts.setdefault(s[r["owner"]]["symbol"].lower(), []).append(r["data"][:, :3].astype(float))

    def reduce(lst):
        a = np.unique(np.vstack(lst).round(5), axis=0)
        return a[ConvexHull(a).vertices]

    return {k: reduce(v) for k, v in pts.items()}


def pieces(k, B=B0, specs=None, T=None):
    if specs is None:
        specs = objects(Config(chess=True), {})
    mask = np.zeros(tuple(RIG[k]["size"][::-1]), np.uint8)
    for i, (name, s) in enumerate(specs.items()):
        if s["kind"] != "piece":
            continue
        x = silhouettes()[s["symbol"].lower()]
        u = project(k, s["pose"], x, True, T)
        cv.fillConvexPoly(mask, cv.convexHull(u.round().astype("i")), 1)
    return mask > 0


@lru_cache(None)
def fixedpieces(k):
    return pieces(k)


def samples(k, a):
    c = cells(a, k)[2:6]
    p = a[fixedpieces(k)]
    quant = np.percentile(p, [2, 6, 10, 16, 24, 33, 45, 57, 67, 76, 84, 92, 98], axis=0)
    floor, wall = [patches(a, k, r) for r in (FLOOR, WALL)]
    # Only the mask and regions fixed before fitting. No held-out cells or backgrounds.
    return dict(cells=c[valid], floor=floor, wall=wall, piece=quant)


@lru_cache(None)
def target(k, led):
    return samples(k, real(k, ON if led else OFF))


def curve(x, y, w, bins=13, reg=1.0):
    # Piecewise-linear monotone camera response, fitted via bounded slope increments.
    t = np.linspace(0, 255, bins)

    def basis(z):
        return np.clip((z[..., None] - t[:-1]) / (t[1] - t[0]), 0, 1)

    eye = np.eye(bins - 1)
    D = np.diff(eye, axis=0)
    step = t[1] - t[0]
    A = basis(x)
    E = basis(np.array([255.0, 242.0, 128.0, 42.0, 16.0]))
    # Control extrapolation and black / white clipping. IRLS discourages outliers.
    W = np.array([2.4, 0.60, 0.24, 0.31, 0.52])
    prior = np.array([255.0, 244.0, 128.0, 38.0, 12.0])
    weights = w.copy()
    B = reg * np.vstack([W[:, None] * E, 0.56 * D, 0.24 * eye])
    Y = reg * np.r_[prior * W, np.zeros(len(D)), np.full(len(eye), step * 0.94)]
    for _ in range(3):
        fit = lsq_linear(
            np.vstack([A * weights[:, None], B]),
            np.r_[y * weights, Y],
            bounds=(0.30 * step, 2.4 * step),
            method="bvls",
        )
        weights = w * (1.0 + ((A @ fit.x - y) / 16.0) ** 2) ** (-0.25)
    return np.interp(np.arange(256), t, np.r_[0, np.cumsum(fit.x)])


def calibrate(k, a, led=False):
    u = samples(k, a)
    v = target(k, led)
    w = dict(cells=1.32 if k in C[:2] else 1.15, floor=1.0, wall=0.72, piece=0.79)
    weights = np.hstack([np.full(len(u[j]), w[j] * np.sqrt(24 / len(u[j]))) for j in w])
    x, y = [np.concatenate([z[j] for j in w]) for z in [u, v]]
    lut = np.stack([curve(x[:, j], y[:, j], weights) for j in range(3)], axis=1)
    return np.clip(lut.round(), 0, 255).astype("u1")


def eval_fit(k, a, led=False):
    u = samples(k, a)
    v = target(k, led)
    stats = {j: mae(u[j], v[j]) for j in u}
    states = (u["cells"] - v["cells"]).mean(1)
    stats["dark_profile"] = float(np.std(states[black[valid]]))
    stats["DE"] = de(u["cells"], v["cells"])
    stats["obj"] = sum(
        stats[j] * w
        for j, w in zip(
            ["cells", "floor", "wall", "piece", "dark_profile"], [0.32, 0.22, 0.11, 0.14, 0.21]
        )
    )
    return stats


def grade(k, raw, led=False):
    a = lens(raw, k)
    lut = calibrate(k, a, led)
    post = cv.LUT(a, lut[None])
    return post, lut, eval_fit(k, post, led)


if __name__ == "__main__":
    ls = [
        "iso100",
        "iso24",
        "iso16",
        "iso12",
        "iso8",
        "iso4",
        "rough0.45",
        "lamp1off",
        "key5",
        "led300000.0",
        "led1000000.0",
    ]
    for k in C[:2]:
        tiles = [real(k)]
        for tag in ls:
            photo = img(F / "iso" / tag / f"{k}.png")
            b, lut, score = grade(k, photo, tag.startswith("led"))
            tiles.append(b)
            print(k, tag, {n: round(z, 2) for n, z in score.items()})
        montage(tiles, ["Four", *ls], F / ("graded-" + k + ".jpg"), 3, 180, 320)
