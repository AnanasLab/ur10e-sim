"""Second finite source test. Fit training poses only, bounded by the room."""

from tools.brdf import *


def main():
    X, Y, H, Z, W = photometry()
    g = surface()
    seed = prototype(light("raster"))
    # Two rectangular elements with one roughness and shared axes.
    p0 = np.r_[seed[:5], -0.22, -3.35, 0.59, 0.56, 0.58]
    std = np.array([0.094, 0.109, 0.13, 0.166, 0.031, 0.13, 0.22, 0.11, 0.20, 0.35])
    bounds = np.array(
        [
            [-0.41, -3.09, 0.31, 0.33, 0.15, -0.48, -3.7, 0.32, 0.28, 0.04],
            [0.045, -2.36, 0.95, 0.98, 0.30, 0.05, -2.88, 0.97, 1.05, 1.9],
        ]
    )
    freq = np.array([m["q1_deg"] for m in frames])
    idx = np.where(train)[0]
    picked = np.unique(np.hstack([idx[::4], idx[np.argsort(freq[idx])[::7]]]))

    def lobe(x, y, h, p):
        return rectangular(x, y, h, np.r_[p[:5], 0.0, 0.0, 0.0, 2.0]) + p[9] * rectangular(
            x, y, h, np.r_[p[5:9], p[4], 0.0, 0.0, 0.0, 2.0]
        )

    def find(balance):
        def residual(q):
            a = p0 + q * std
            h = lobe(X[picked], Y[picked], H[picked], a)
            dif = normalized(h, W[picked]) - normalized(Z[picked], W[picked])
            h8 = lobe(*g[:3], a)
            dif8 = normalized(h8, g[4]) - normalized(g[3], g[4])
            return np.r_[dif.ravel() * 0.105, balance * dif8.ravel(), 0.09 * q]

        r = least_squares(
            residual,
            np.full(len(p0), 0.105),
            bounds=(bounds - p0) / std,
            loss="soft_l1",
            f_scale=0.046,
            max_nfev=120,
        )
        return p0 + r.x * std

    results = {}
    for balance in [1.6, 3.8, 6.0, 10.0]:
        a = find(balance)
        f = normalized(lobe(X, Y, H, a), W) - normalized(Z, W)
        f8 = normalized(lobe(*g[:3], a), g[4]) - normalized(g[3], g[4])
        scores = dict(train_mean=float(abs(f[train]).mean()), training8=float(abs(f8).mean()))
        print(balance, np.round(a, 4).tolist(), scores, flush=True)
        results[str(balance)] = dict(params=a.tolist(), **scores)
    write(Q / "compound.json", results)


if __name__ == "__main__":
    main()
