"""Estimate the projected support of ceiling diffusers with a common BRDF from training poses."""

from tools.ceiling import *
from scipy.optimize import least_squares
from scipy.special import ndtr

# Starting footprints inferred from the unobstructed edges. The unobserved far edge is weakly constrained.
prior = [
    [-0.16, -1.087, 0.65, 0.59, 115],
    [-0.166, -2.047, 0.687, 0.64, 137],
    [-2.476, -1.186, 0.635, 0.675, 67],
    [2.523, -1.126, 0.598, 0.64, 74],
    [-0.283, 1.215, 0.63, 0.625, 128],
    [-3.35, -1.12, 0.60, 0.65, 138],
    [-2.277, -3.212, 0.64, 0.65, 93],
    [2.62, -3.281, 0.69, 0.66, 86],
    [3.135, -1.26, 0.66, 0.65, 102],
]


def project_rays():
    rng = np.random.default_rng(4113)
    rays = np.load(D / "rays.npz")
    out = []
    for j, L in enumerate(prior):
        p = np.array(L)
        queries = []
        for tag in rays.files:
            data = rays[tag]
            moving = tag.startswith("move-")
            if moving and int(tag.split("-")[-2]) > 12:
                continue
            u = sample(data, 2.18)
            mask = (np.abs(u - p[:2]) < (0.5 * p[2:4] + 0.215)).all(1) & np.isfinite(data[:, 6])
            if mask.sum() < 18:
                continue
            m = np.flatnonzero(mask)
            sel = rng.choice(m, min(len(m), 175 if moving else 750), replace=False)
            X = u[sel]
            gain = np.where((data[sel, 2] < 0.0), 1.0, 1.0)
            y = data[sel, 6]
            k = next(k for k in C if tag.endswith(k))
            base = np.percentile(data[np.isfinite(data[:, 6]), 6], 35.0)
            queries.append((tag, X, y, base, moving))
        if not queries:
            out.append(dict(id=j, peak=[*p[:2], 2.18, *p[2:4], 0.24, 0.018], clips=[]))
            continue
        X = np.concatenate([q[1] for q in queries])
        gray = np.concatenate([q[2] for q in queries])
        base = np.concatenate([np.repeat(q[3], len(q[1])) for q in queries])
        adjust = np.concatenate([np.repeat(1.0 if not q[4] else 0.49, len(q[1])) for q in queries])
        # Normalize exposure by the diffuse return and give still frames more weight.
        ref = gray - base
        sz = np.array([0.086, 0.092, 0.080, 0.091, 36, 0.0095])
        zero = np.r_[p, 0.019]

        def prediction(u, coords):
            a = zero + sz * u
            Z = coords - a[:2]
            spec = np.prod(ndtr((Z + 0.5 * a[2:4]) / a[5]) - ndtr((Z - 0.5 * a[2:4]) / a[5]), axis=-1)
            return spec * a[4]

        def residual(u):
            return np.r_[(prediction(u, X) - ref) * adjust, 112.0 * u]

        opt = least_squares(
            residual,
            np.zeros(6),
            loss="soft_l1",
            f_scale=19,
            max_nfev=100,
            bounds=([-2.0, -2.0, -2.0, -2.0, -1.6, -1.65], [2.0, 2.0, 2.0, 2.0, 2.0, 2.5]),
        )
        a = zero + sz * opt.x
        stats = []
        for tag, U, Y, b, moving in queries:
            r = prediction(opt.x, U)
            stats.append(
                dict(
                    id=tag,
                    n=len(U),
                    bright=int(np.count_nonzero(Y > b + 50)),
                    empty=np.abs(Y - b).mean(),
                    prior=np.abs(prediction(np.zeros(6), U) - Y + b).mean(),
                    fit=np.abs(r - Y + b).mean(),
                )
            )
        gain = max(0.021, ((min(255, 117.0 + float(a[4])) / 255.0) ** 2.2 - (117.0 / 255.0) ** 2.2))
        peak = [*a[:2], 2.18, *a[2:4], gain, a[5]]
        q = dict(id=j, peak=peak, init=zero, fitted=a, n=len(X), clips=stats)
        out.append(q)
        print(
            j,
            len(X),
            np.round(a, 3),
            "vs no light, prior, fit",
            np.round([np.mean([s[v] for s in stats]) for v in ["empty", "prior", "fit"]], 2),
        )
    write(D / "estimate.json", plain(out))
    return out


if __name__ == "__main__":
    project_rays()
