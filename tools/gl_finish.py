"""Optimise material reflectances on two physical captures; evaluate the same parameters on independent cameras and poses later."""

from tools.mj_finish import *
from sorbonne.gl import Raster
from sorbonne.light import light
from scipy.optimize import lsq_linear

D = DEST / "raster-finish"
bounds = {
    "rasterLighting.0": (-0.060, 0.095),
    "rasterLighting.1": (-0.154, 0.18),
    "rasterLighting.3": (-0.07, 0.08),
    "rasterBoard.0": (-0.155, 0.155),
    "rasterBoard.1": (-0.175, 0.235),
    "rasterBoard.2": (-0.155, 0.34),
    "rasterMaterial.0": (-0.15, 0.16),
    "rasterMaterial.1": (-0.185, 0.29),
    "rasterMaterial.2": (-0.020, 0.025),
    "rasterMaterial.3": (-0.185, 0.18),
    "rasterRoom.0": (-0.087, 0.043),
    "rasterRoom.1": (-0.110, 0.079),
    "rasterRoom.2": (-0.10, 0.105),
    "rasterRoom.3": (-0.34, 0.235),
    "channels.0": (-0.32, 0.19),
    "channels.1": (-0.215, 0.26),
    "channels.2": (-0.21, 0.23),
    "rasterLED.0": (-0.045, 0.082),
    "rasterSpec.1": (-0.12, 0.18),
    "rasterSpec.2": (-0.18, 0.19),
}
extra = {
    "studioBase.0": (-0.086, 0.053),
    "studioBase.1": (-0.097, 0.094),
    "studioOcclusion.0": (-0.13, 0.14),
    "studioOcclusion.2": (-0.147, 0.134),
    "studioOcclusion.3": (-0.149, 0.194),
    "studioWall.0": (-0.207, 0.235),
    "studioWall.3": (-0.046, 0.208),
    "studioStrip.0": (-0.112, 0.21),
    "studioStrip.1": (-0.39, 0.53),
    "studioStrip.2": (-0.26, 0.66),
    "studioTint.0": (-0.139, 0.137),
    "studioTint.2": (-0.148, 0.168),
    "studioFinish.0": (-0.22, 0.19),
    "studioFinish.1": (-0.13, 0.21),
}


class Capture:
    def __init__(self, m, led):
        self.fit = Regions(m, led)
        self.mode = m
        self.led = led
        cfg = Config(engine="mujoco", chess=True, quality=m, led=led)
        self.r = r = Raster(cfg, m, led)
        r.reset(self.fit.q["specs"])
        rng = np.random.default_rng(7633 + int(led))
        self.bank = []
        for k in C:
            for group, (xy, truth) in self.fit.outline[k].items():
                if group not in GROUPS:
                    continue
                idx = rng.choice(len(truth), min(1572, len(truth)), replace=False)
                v, u = [a[idx] for a in xy]
                ok = (u // 70 + 2 * (v // 70)) % 4 != 0
                self.bank.append((k, (v, u), truth[idx], ok, group, GROUPS[group]))
        self.sel = np.repeat(np.concatenate([g[3] for g in self.bank]), 3)
        w = np.concatenate([np.full(len(b[2]), b[-1] / len(b[2])) for b in self.bank])
        self.weights = np.repeat(w / w.sum(), 3)

    def capture(self, p):
        r = self.r
        q = self.fit.q
        r.ctx.__enter__()
        profile = p["roomProfile"] if self.mode == "studio" else p["roomProfiles"][self.mode]
        r.room_profile = profile
        r.lighting(p)
        return r.capture(q["links"], q["cams"], q["specs"])[0]

    def residual(self, p):
        ims = {k: convert(self.mode, self.led, k)(a, None) for k, a in self.capture(p).items()}
        return np.concatenate([(ims[k][xy] - t).reshape(-1) for k, xy, t, *_ in self.bank])

    def close(self):
        self.r.ctx.__enter__()
        self.r.close()


def optimize(modes):
    studio = modes == ["studio"]
    home = D / modes[0]
    home.mkdir(exist_ok=True, parents=True)
    p = light("studio" if studio else "raster")
    b = {
        **bounds,
        **(
            extra
            if studio
            else {
                "rasterAcrylic.0": (-0.088, 0.154),
                "rasterAcrylic.2": (-0.11, 0.16),
                "rasterAcrylic.3": (-0.133, 0.158),
            }
        ),
    }
    high = 1.5
    with ExitStack() as stack:
        runs = []
        for m in modes:
            for led in [False, True]:
                r = Capture(m, led)
                runs.append(r)
                stack.callback(r.close)
        sel = np.concatenate([r.sel for r in runs])
        w = np.concatenate([r.weights for r in runs])
        keys = list(b)
        lo, hi = np.array(list(b.values())).T
        prior = np.maximum(-lo, hi)

        def params(a):
            q = deepcopy(p)
            for name, delta in zip(keys, a):
                k, i = name.split(".")
                i = int(i)
                vectors = (
                    [q[k]]
                    if k != "channels"
                    else [q["roomProfile"][k]]
                    if studio
                    else [z[k] for z in q["roomProfiles"].values()]
                )
                for v in vectors:
                    v[i] = float(max(0.001, v[i] + delta))
            return q

        def residual(a):
            q = params(a)
            return np.concatenate([r.residual(q) for r in runs])

        def mae(e, keep):
            return (abs(e[keep]) * w[keep]).sum() / w[keep].sum()

        def render(tag, q):
            out = {}
            for r in runs:
                suffix = r.mode + ("-on" if r.led else "-off")
                z = r.fit.score(r.capture(q), home / tag / suffix)
                v = z["avg"]
                print(
                    tag,
                    suffix,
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
                out[suffix] = z
            return dict(tag=tag, q=q, rows=out)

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
        keep = keep + np.arange(len(keep)) % 3
        for n in range(4):
            step = prior * (0.26 if n == 0 else 0.19 if n < 3 else 0.135)
            J = []
            for j in range(len(x)):
                delta = step[j] if x[j] + step[j] <= hi[j] else -step[j]
                u = x.copy()
                u[j] += delta
                J.append((residual(u)[keep] - e[keep]) / delta * prior[j])
            g = np.array(J).T
            e0 = e[keep]
            a = np.sqrt(w[keep] / w[keep].sum() / np.sqrt(7.0**2 + e0**2))
            reg = 0.049
            out = lsq_linear(
                np.vstack([g * a[:, None], np.diag(np.full(len(x), reg**0.5))]),
                -np.r_[a * e0, (reg**0.5) * x / prior],
                bounds=((lo - x) / prior, (hi - x) / prior),
                method="bvls",
            )
            proposals = [(x, e)]
            for gain in [1.0, 0.61, 0.3]:
                trial = np.clip(x + gain * prior * out.x, lo, hi)
                proposals.append((trial, residual(trial)))
            x, e = min(proposals, key=lambda t: mae(t[1], sel) + 0.09 * np.mean((t[0] / prior) ** 2))
            trials.append(dict(x=x.tolist(), fit=mae(e, sel), reserve=mae(e, ~sel)))
            print(n, trials[-1]["fit"], trials[-1]["reserve"], flush=True)
        best = min(trials, key=lambda t: t["reserve"] + 0.15 * t["fit"])
        frames.append(render("choice", params(np.array(best["x"]))))
        print(dict(zip(keys, best["x"])), flush=True)
        write(home / "finish.json", plain(dict(bounds=b, trials=trials, selected=best, frames=frames)))


if __name__ == "__main__":
    optimize(sys.argv[1:] or ["studio"])
