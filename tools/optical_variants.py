"""Test a channel-dependent falloff and stronger neutral-color constraints on fit data.

Coefficients are still global (no position priors except optical radius). No extra
operation in either CPU or CUDA. No changes to the veneer or hand-painted light.
"""

from tools.camera import *
from tools.surfaces import convert
from scipy.linalg import block_diag
from itertools import product

OUT = F / "optical-variants"


def response(k, x, y, weights, r, groups, level, cp, balance, tilt, neutral=0.0):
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
    w[groups == -2] *= level
    w[groups == 0] *= balance
    w[groups == 5] *= 1.15
    w[groups == 6] *= 1.18
    w[groups == -1] *= 1.12
    mats = []
    for c in range(3):
        mats.append(
            np.column_stack(
                [basis(x[:, c]), x[:, [(c + 1) % 3, (c + 2) % 3]] - x[:, c : c + 1], r * x[:, c]]
            )
        )
    mat = block_diag(*mats)
    tar = y.T.ravel()
    target = block_diag(B, np.diag([cp, cp, cp * 1.25]))
    cross = np.zeros((3, 45))
    for j in range(3):
        cross[j, 14 + 15 * j] = tilt
        cross[j, 14 + 15 * ((j + 1) % 3)] = -tilt
    reg = np.vstack([block_diag(*([target] * 3)), cross])
    con = np.r_[np.tile(np.r_[Y, np.zeros(3)], 3), np.zeros(3)]
    if neutral:
        # Tie the two chromatic deviations of each neutral response. These
        # constraints regularise shadows without assuming perfectly grey light.
        guide = np.linspace(13, 240, 13)
        penalty = neutral * np.clip(1.34 - guide / 300, 0.64, 1.0)
        neutral_mat = np.zeros((39, 45))
        for j in range(3):
            block = basis(guide) * penalty[:, None]
            neutral_mat[13 * j : 13 * j + 13, 15 * j : 15 * j + 12] = block
            u = (j + 1) % 3
            neutral_mat[13 * j : 13 * j + 13, 15 * u : 15 * u + 12] = -block
        reg = np.vstack([reg, neutral_mat])
        con = np.r_[con, np.zeros(len(neutral_mat))]
    lower = np.tile([*[0.31 * step] * 12, -0.29, -0.29, -0.24], 3)
    upper = np.tile([*[2.4 * step] * 12, 0.29, 0.29, 0.12], 3)
    wt = np.tile(w, 3)
    for _ in range(4):
        a = (mat.T * wt**2) @ mat + reg.T @ reg
        b = (mat.T * wt**2) @ tar + reg.T @ con
        R = np.linalg.cholesky(a)
        z = lsq_linear(R.T, np.linalg.solve(R, b), bounds=(lower, upper), method="bvls", tol=1.0e-8).x
        wt = np.tile(w, 3) * (1.0 + ((mat @ z - tar) / 14.0) ** 2) ** (-0.25)
    for c in range(3):
        a = c * 15
        channels.append(np.interp(np.arange(256), t, np.r_[0, np.cumsum(z[a : a + 12])]))
        p.extend(z[a + 12 : a + 15])
    p += geometry(k)
    return plain(dict(lut=np.array(channels).T, shape=RIG[k]["size"][::-1], parameters=p))


def render(mode, led):
    stem = mode + ("-on" if led else "-off")
    dst = OUT / stem
    dst.mkdir(parents=True, exist_ok=True)
    stats = {}
    originals = read(ART / "optics" / (stem + ".json"))
    profile = dict(originals)
    for k in C:
        raw = img(F / "set7" / stem / (k + "-raw.png"))
        original = convert(mode, led, k)(raw, None)
        target = real(k, ON if led else OFF)
        indata = xy(k, raw, led)
        a = evaluate(k, led, original, target)
        best = a["objective"]
        winner = "baseline"
        output = original
        scores = {"baseline": a}
        for j, (wc, cp, bg, tilt) in enumerate(
            product([0.95, 1.58], [92, 146], [0.28, 1.1], [116.0, 450.0])
        ):
            p = response(k, *indata, wc, cp, bg, tilt)
            name = f"c{j:02d}"
            x = Response(warp(k), p)(raw)
            d = scores[name] = evaluate(k, led, x, target)
            d["settings"] = dict(cell=wc, cp=cp, room=bg, lock=tilt)
            # Guard saturation, foreground, and wall accuracy independently.
            if (
                d["objective"] + 0.06 < best
                and d["all"] <= a["all"] + 0.15
                and d["wall"] <= a["wall"] + 0.2
                and d["fg"] <= a["fg"] + 0.26
                and d["cell"] <= a["cell"] + 0.6
                and d["clip"] <= a["clip"] + 0.003
                and d["apparatus"] <= a["apparatus"] + 0.12
            ):
                winner = name
                best = d["objective"]
                profile[k] = p
                output = x
        stats[k] = dict(winner=winner, scores=scores)
        put(dst / (k + ".png"), output)
        if winner != "baseline":
            montage([target, original, output], ["real", "v9", winner], dst / (k + ".jpg"), 3, 282, 470)
        v = scores[winner]
        print(
            stem,
            k,
            winner,
            "delta",
            np.round([v[q] - a[q] for q in ("all", "apparatus", "wall", "cell", "other")], 2),
        )
    write(dst / "scores.json", plain(stats))
    write(dst / "chosen.json", plain(profile))


if __name__ == "__main__":
    for m in sys.argv[1:]:
        for ld in (True, False):
            render(m, ld)
