"""Calibrate channel response, colour mixing and radial falloff using the two named training cases.

The model is global per camera. No image, masks, real-cell IDs, board location
or simulation-specific label maps reach the observation function. A coarse
checkerboard partition of the train cameras is used for model selection.
"""

from tools.score import *
from sorbonne.optics import Response
from tools.lighting import P
from scipy.optimize import lsq_linear
from functools import lru_cache
import sys

TARGETS = ("000622", "002259")
D = F / "optics"


@lru_cache(None)
def geometry(k):
    w, h = RIG[k]["size"]
    K = np.array(RIG[k]["K"])
    cx, cy = K[:2, 2]
    inv = 4.0 / (w * w + h * h)
    return [cx, cy, inv]


def radial(k, u, v):
    x, y, a = geometry(k)
    return ((u - x) ** 2 + (v - y) ** 2) * a - 0.33


@lru_cache(None)
def labels(k, led):
    g = TARGETS[led]
    q = public(CASES[g])
    m = load(g, k)[0]
    v, u = np.indices(m.shape, dtype=np.int32)
    fine = ((u // 70 + 2 * (v // 70)) % 4) == 0
    mask = (m != 1) & fine
    # Hold out the board itself. Only 24 central cell medians are used for estimation.
    uv = project(k, q["B"], P, T=q["cams"][k])
    d = radial(k, uv[:, :, 0], uv[:, :, 1])
    rng = np.random.default_rng(C.index(k) * 13 + led + 99)
    pools = []
    groups = [([5], 0.97), ([6, 11], 0.98), ([4], 0.26), ([7, 8, 9], 0.78), ([0], 0.85), ([2, 3], 0.53)]
    for codes, wt in groups:
        inside = cv.erode(np.isin(m, codes).astype("u1"), np.ones((7, 7), "u1")).astype(bool)
        ids = np.where((inside & ~fine).ravel())[0]
        if len(ids) < 80:
            continue
        choice = rng.choice(ids, size=min(len(ids), 660), replace=False)
        y, x = np.unravel_index(choice, m.shape)
        weight = wt * np.sqrt(24.0 / len(choice))
        pools.append(
            (codes, y, x, radial(k, x.astype(float), y.astype(float)), np.full(len(x), weight))
        )
    return m, mask, d, pools, q


def get_cells(x, k, q):
    return cells(x, k, q["B"], T=q["cams"][k])[2:6]


def xy(k, raw, led):
    target = real(k, ON if led else OFF)
    a = lens(raw, k)
    m, mask, dist, pools, q = labels(k, led)
    x = []
    y = []
    d = []
    w = []
    groups = []
    for codes, v, u, r, b in pools:
        x.append(a[v, u])
        y.append(target[v, u])
        d.append(r)
        w.append(b)
        groups.extend([codes[0]] * len(v))
    # Percentile anchors preserve distinct bright and dark pieces while reducing pose bias.
    for j in (2, 3):
        sel = m == j
        if sel.sum() < 200:
            continue
        levels = [3, 8, 16, 24, 35, 48, 61, 72, 81, 91, 97]
        for z, buf in [(a, x), (target, y)]:
            buf.append(np.percentile(z[sel], levels, axis=0))
        v, u = np.where(sel)
        d.append(np.full(len(levels), np.mean(radial(k, u, v))))
        w.append(np.full(len(levels), 0.90))
        groups.extend([-1] * len(levels))
    for z, buf in [(a, x), (target, y)]:
        buf.append(get_cells(z, k, q)[valid])
    d.append(dist[valid])
    w.append(np.full(np.sum(valid), 1.52 if k in C[:2] else 1.28))
    groups.extend([-2] * np.sum(valid))
    return (
        np.vstack(x).astype(float),
        np.vstack(y).astype(float),
        np.hstack(w),
        np.hstack(d),
        np.array(groups),
    )


def tune(k, x, y, weights, r, groups, level):
    # Joint linear model for channel knots, differences from the other two
    # channels and sensor falloff. Use a single shared radial coefficient.
    channels = []
    p = []
    t = np.linspace(0.0, 255.0, 13)
    step = t[1]
    eye = np.eye(12)
    diff = np.diff(eye, axis=0)

    def basis(z):
        return np.clip((z[:, None] - t[:-1]) / step, 0, 1)

    E = basis(np.array([255.0, 242.0, 128.0, 42.0, 16.0]))
    W = np.array([2.4, 0.60, 0.24, 0.31, 0.52])
    prior = np.array([255.0, 244.0, 128.0, 38.0, 12.0])
    B = np.vstack([W[:, None] * E, 0.69 * diff, 0.29 * eye])
    Y = np.r_[prior * W, np.zeros(len(diff)), np.full(len(eye), step * 0.94)]
    w = weights.copy()
    if level in ("balanced", "tone"):
        w[groups >= 0] *= 0.67
    if level == "scene":
        w[groups >= 0] *= 1.28
    if level == "objects":
        w[groups == 0] *= 0.23
    lim = dict(tone=1.0e-7, balanced=0.16, scene=0.24, objects=0.24)[level]
    cp = dict(tone=300.0, balanced=185.0, scene=128.0, objects=128.0)[level]
    mat = np.zeros((len(x) * 3, 43))
    tar = np.zeros(len(x) * 3)
    reg = np.zeros((sum(B.shape[:1]) * 3 + 7, 43))
    con = np.zeros(len(reg))
    for c in range(3):
        a, b = c * 14, c * len(x)
        mat[b : b + len(x), a : a + 12] = basis(x[:, c])
        mat[b : b + len(x), a + 12 : a + 14] = x[:, [(c + 1) % 3, (c + 2) % 3]] - x[:, c : c + 1]
        mat[b : b + len(x), -1] = r * x[:, c]
        tar[b : b + len(x)] = y[:, c]
        reg[c * len(B) : (c + 1) * len(B), a : a + 12] = B
        con[c * len(B) : (c + 1) * len(B)] = Y
        reg[-7 + 2 * c, a + 12] = cp
        reg[-6 + 2 * c, a + 13] = cp
    reg[-1, -1] = 2.0 * cp
    lower = np.r_[np.tile([*[0.30 * step] * 12, -lim, -lim], 3), -lim]
    upper = np.r_[np.tile([*[2.4 * step] * 12, lim, lim], 3), min(lim, 0.12)]
    wt = np.tile(w, 3)
    for _ in range(4):
        # Orthogonalisation by the small normal matrix reduces the CPU load.
        a = (mat.T * wt**2) @ mat + reg.T @ reg
        b = (mat.T * wt**2) @ tar + reg.T @ con
        R = np.linalg.cholesky(a)
        z = lsq_linear(R.T, np.linalg.solve(R, b), bounds=(lower, upper), method="bvls", tol=1.0e-8).x
        wt = np.tile(w, 3) * (1.0 + ((mat @ z - tar) / 16.0) ** 2) ** (-0.25)
    for c in range(3):
        a = c * 14
        channels.append(np.interp(np.arange(256), t, np.r_[0, np.cumsum(z[a : a + 12])]))
        p.extend([z[a + 12], z[a + 13], z[-1]])
    p += geometry(k)
    return plain(dict(lut=np.array(channels).T, shape=RIG[k]["size"][::-1], parameters=p))


def evaluate(k, led, image, target):
    m, mask, dist, pools, q = labels(k, led)

    def avg(v):
        return (
            float(np.mean(cv.mean(cv.absdiff(image, target), v.astype("u1"))[:3]))
            if np.sum(v) > 20
            else None
        )

    d = dict(
        all=avg(mask),
        apparatus=avg(mask & (m != 0)),
        table=avg(mask & (m == 5)),
        wall=avg(mask & np.isin(m, [6, 11])),
        fg=avg(mask & np.isin(m, [2, 3, 4, 8, 9])),
        bg=avg(mask & (m == 0)),
        clip=float(np.mean(np.all(image > 250, 2))),
    )
    u = get_cells(image, k, q)
    v = get_cells(target, k, q)
    d.update(cell=de(u[valid], v[valid]), other=de(u[~valid], v[~valid]))
    # No C or F observations in the selection function.
    d["objective"] = (
        0.28 * d["all"]
        + 0.25 * d["apparatus"]
        + 0.12 * d["wall"]
        + 0.07 * d["fg"]
        + 0.08 * d["table"]
        + 0.27 * d["cell"]
        + 30 * max(0.0, d["clip"] - 0.06)
    )
    return d


def fit(folder, mode, led, save):
    suffix = "-on" if led else "-off"
    f = folder / (mode + suffix)
    out = D / (mode + suffix)
    out.mkdir(exist_ok=True, parents=True)
    stats = {}
    chosen = {}
    for k in C:
        raw = img(f / (k + "-raw.png"))
        original = img(f / (k + ".png"))
        target = real(k, ON if led else OFF)
        indata = xy(k, raw, led)
        a = evaluate(k, led, original, target)
        best = a["objective"]
        winner = "atlas"
        output = original
        scores = {"atlas": a}
        for level in ("tone", "balanced", "objects", "scene"):
            p = tune(k, *indata, level)
            x = Response(warp(k), p)(raw)
            d = scores[level] = evaluate(k, led, x, target)
            # Avoid regressions on the object/stand metrics to chase the background.
            if (
                d["objective"] + 0.06 < best
                and d["cell"] <= a["cell"] + 1.25
                and d["apparatus"] <= a["apparatus"] + 0.4
            ):
                winner = level
                best = d["objective"]
                chosen[k] = p
                output = x
        stats[k] = dict(winner=winner, scores=scores)
        put(out / (k + ".png"), output)
        v = scores[winner]
        print(
            mode,
            suffix,
            k,
            winner,
            "before -> after",
            np.round(
                [
                    a["all"],
                    v["all"],
                    a["apparatus"],
                    v["apparatus"],
                    a["cell"],
                    v["cell"],
                    a["other"],
                    v["other"],
                ],
                2,
            ),
        )
    write(out / "scores.json", plain(stats))
    write(out / "chosen.json", plain(chosen))
    if save:
        dest = ART / "optics"
        dest.mkdir(exist_ok=True)
        write(dest / (mode + suffix + ".json"), plain(chosen))


def run(folder, modes, save):
    for mode in modes:
        for led in (False, True):
            fit(folder, mode, led, save)
        for k in C:
            tiles = []
            labels = []
            for suffix, g in [("-off", OFF), ("-on", ON)]:
                tiles.extend(
                    [
                        real(k, g),
                        img(folder / (mode + suffix) / (k + ".png")),
                        img(D / (mode + suffix) / (k + ".png")),
                    ]
                )
                labels.extend([suffix, "before", mode])
            montage(tiles, labels, D / (mode + "-" + k + ".jpg"), 3, 240 if k in C[:2] else 315, 420)


if __name__ == "__main__":
    args = sys.argv[1:]
    save = "--save" in args
    if save:
        args.remove("--save")
    run(F / args.pop(0), args, save)
