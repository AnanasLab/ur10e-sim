"""Small robust inverse rendering problem in native MuJoCo using global material parameters only."""

from tools.mj_materials import *
from sorbonne.mjlight import material
from scipy.optimize import lsq_linear
from contextlib import ExitStack

D = DEST / "finish"
# Coefficients shared by every pose and LED setting. No view-dependent material parameters.
BOUNDS = {
    "floor": (-0.50, 0.24),
    "east": (-0.22, 0.25),
    "back": (-0.45, 0.16),
    "room": (-0.33, 0.36),
    "east_g": (-0.04, 0.04),
    "east_b": (-0.06, 0.07),
    "room_b": (-0.08, 0.08),
    "al": (-0.24, 0.80),
    "arm": (-0.26, 0.32),
    "arm_b": (-0.045, 0.055),
    "pale": (-0.13, 0.14),
    "dark": (-0.04, 0.05),
    "wood": (-0.065, 0.16),
    "wood_r": (-0.14, 0.0),
    "wood_g": (-0.14, 0.0),
    "base": (-0.08, 0.07),
    "base_b": (-0.055, 0.065),
    "base_r": (-0.045, 0.045),
    "short": (-0.12, 0.15),
    "frost": (-0.12, 0.15),
}
GROUPS = {
    "room": 2.65,
    "metal": 0.61,
    "robot": 1.08,
    "walls": 1.56,
    "base": 2.05,
    "board": 2.28,
    "center": 0.38,
    "clock": 0.34,
}


def update(p, x):
    q = deepcopy(p)
    s = q["surfaces"]
    for name, prefix in [
        ("Baked_East", "east"),
        ("Baked_Floor", "floor"),
        ("Baked_Back", "back"),
        ("Anodized_aluminium", "al"),
        ("LinkGrey", "arm"),
        ("pale", "pale"),
        ("Acrylic_guards", "short"),
        ("Frosted_PMMA___long_backing", "frost"),
    ]:
        v = deepcopy(material("v__" + name, q, False))
        c = np.array(v["rgba"][:3]) * (1 + x[prefix])
        if prefix == "arm" or prefix == "east":
            c[2] += x[prefix + "_b"]
        if prefix == "east":
            c[1] += x["east_g"]
        v["rgba"][:3] = np.clip(c, 0.005, 1.0).tolist()
        s[name] = v
    det = deepcopy(material("Baked_view_right", q, False))
    c = np.array(det["rgba"][:3]) * (1 + x["room"])
    c[2] += x["room_b"]
    det["rgba"][:3] = np.clip(c, 0.005, 1.0).tolist()
    q["detail"] = det
    q["wood"] += x["wood"]
    s["board"] = dict(rgba=[1 + x["wood_r"], 1 + x["wood_g"], 1.0, 1.0], emission=q["wood"])
    q["base"] += x["base"]
    z = material("specular", q, False)
    z["rgba"][0] += x["base_r"]
    z["rgba"][2] += x["base_b"]
    s["specular"] = z
    z = material("ebony", q, False)
    # Mirror the default emission value when it is zero.
    z["emission"] = max(0.0, x["dark"])
    s["ebony"] = z
    return q


class Rays(Pass):
    def __init__(self, led):
        super().__init__(led)
        rng = np.random.default_rng(7633 + int(led))
        self.bank = []
        for k in C:
            for group, (xy, truth) in self.fit.outline[k].items():
                if group not in GROUPS:
                    continue
                idx = rng.choice(len(truth), min(1700, len(truth)), replace=False)
                v, u = [a[idx] for a in xy]
                ok = (u // 70 + 2 * (v // 70)) % 4 != 0
                self.bank.append((k, (v, u), truth[idx], ok, group, GROUPS[group]))
        self.sel = np.repeat(np.concatenate([g[3] for g in self.bank]), 3)
        w = np.concatenate([np.full(len(b[2]), b[-1] / len(b[2])) for b in self.bank])
        self.weights = np.repeat(w / w.sum(), 3)

    def capture(self, p):
        r = self.r
        q = self.fit.q
        r.gl.make_current()
        for key, a in self.reset.items():
            getattr(r.m, "mat_" + key)[:] = a
        apply(r.m, p, p["lights"], self.led, self.ids)
        x, _ = r.capture(q["links"], q["cams"], q["specs"])
        return x

    def residual(self, p):
        ims = {k: convert("mj", self.led, k)(a, None) for k, a in self.capture(p).items()}
        return np.concatenate([(ims[k][xy] - t).reshape(-1) for k, xy, t, *_ in self.bank])


def fit():
    D.mkdir(parents=True, exist_ok=True)
    p = parameters()
    with ExitStack() as stack:
        runs = []
        for led in [False, True]:
            r = Rays(led)
            runs.append(r)
            stack.callback(r.close)
        sel = np.concatenate([r.sel for r in runs])
        w = np.concatenate([r.weights for r in runs])
        keys = list(BOUNDS)
        lo, hi = np.array(list(BOUNDS.values())).T
        prior = np.maximum(-lo, hi)

        def params(a):
            return update(p, dict(zip(keys, a)))

        def residual(a):
            q = params(a)
            return np.concatenate([r.residual(q) for r in runs])

        def mae(e, keep):
            return (abs(e[keep]) * w[keep]).sum() / w[keep].sum()

        def render(tag, q):
            a, b = [r.score(q, D / tag / ("on" if r.led else "off")) for r in runs]
            v = merge(a["avg"], b["avg"])
            print(
                tag,
                np.round(
                    [
                        v[k]
                        for k in (
                            "room",
                            "metal",
                            "robot",
                            "walls",
                            "board",
                            "base",
                            "strip",
                            "clock",
                            "dev",
                        )
                    ],
                    2,
                ),
                flush=True,
            )
            return dict(tag=tag, q=q, avg=v, off=a, on=b)

        frames = [render("prior", p)]
        x = np.zeros(len(keys))
        e = residual(x)
        f0 = np.concatenate([r.residual(p) for r in runs])
        print(
            "initial",
            mae(f0, sel),
            mae(f0, ~sel),
            "identity",
            mae(e, sel),
            mae(e, ~sel),
            np.max(abs(e - f0)),
            flush=True,
        )
        trials = [dict(x=x.tolist(), fit=mae(e, sel), reserve=mae(e, ~sel))]
        keep = np.flatnonzero(sel)[::3]
        # Rotate the channel rather than optimising just the first one.
        keep = keep + np.arange(len(keep)) % 3
        for n in range(5):
            step = prior * (0.25 if n == 0 else 0.19 if n < 3 else 0.11)
            J = []
            for j in range(len(x)):
                delta = step[j] if x[j] + step[j] <= hi[j] else -step[j]
                u = x.copy()
                u[j] += delta
                J.append((residual(u)[keep] - e[keep]) / delta * prior[j])
            g = np.array(J).T
            e0 = e[keep]
            a = np.sqrt(w[keep] / w[keep].sum() / np.sqrt(7.0**2 + e0**2))
            reg = 0.085
            out = lsq_linear(
                np.vstack([g * a[:, None], np.diag(np.full(len(x), reg**0.5))]),
                -np.r_[a * e0, (reg**0.5) * x / prior],
                bounds=((lo - x) / prior, (hi - x) / prior),
                method="bvls",
            )
            proposals = [(x, e)]
            for gain in [1.0, 0.64, 0.32]:
                trial = np.clip(x + gain * prior * out.x, lo, hi)
                proposals.append((trial, residual(trial)))
            x, e = min(proposals, key=lambda t: mae(t[1], sel) + 0.09 * np.mean((t[0] / prior) ** 2))
            trials.append(dict(x=x.tolist(), fit=mae(e, sel), reserve=mae(e, ~sel)))
            print(n, trials[-1]["fit"], trials[-1]["reserve"], flush=True)
        best = min(trials, key=lambda t: t["reserve"] + 0.15 * t["fit"])
        frames.append(render("choice", params(np.array(best["x"]))))
        print(dict(zip(keys, best["x"])), flush=True)
        write(
            D / "finish.json", plain(dict(bounds=BOUNDS, trials=trials, selected=best, frames=frames))
        )


if __name__ == "__main__":
    fit()
