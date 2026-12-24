"""Calibrate the luminous distribution in real renderer outputs. Training frames only."""

from tools.brdf import *
from sorbonne.gl import Raster
from tools.grade import grade
from tools.coatings import panel_score
from tools.floorlamp import residual
from sorbonne.cycles import plain
from scipy.stats import qmc
import itertools, time


def params(p, a, power, shade, blur, fresnel):
    p = deepcopy(p)
    x, y, w, h, rough, x2, y2, w2, h2, strength = a
    L = p["lights"][1]
    L[:2] = [x, y]
    L[5] *= power * (w * h) / (L[3] * L[4])
    L[3:5] = [w, h]
    p.update(rough=rough, rasterCoat=[strength, shade, blur, fresnel], rasterSecondary=[x2, y2, w2, h2])
    return p


def candidates():
    a = read(Q / "compound.json")
    b = read(Q / "optics.json")
    p = read(F / "glfit/best.json")
    yield "original", p
    for name in ["6.0", "10.0", "3.8", "1.6", "rectangle", "fixed"]:
        if name in a:
            par = a[name]["params"]
        else:
            par = b[name]["params"][:5] + [0.0, 0.0, 0.4, 0.4, 0.0]
        for i, (power, shade) in enumerate(itertools.product([0.50, 0.73, 1.03], [0.0, 0.55])):
            yield f"{name}_{i}", params(p, par, power, shade, 2.0, 0.0)
    for j, t in enumerate(qmc.Halton(11, seed=7087).random(76)):
        p1 = a["6.0"]["params"]
        p2 = a["10.0"]["params"]
        x = t.tolist()
        A = np.array(p1) * (1.0 - x[0]) + np.array(p2) * x[0]
        A[:2] += (np.array(x[1:3]) - 0.5) * [0.048, 0.128]
        A[4] += (x[3] - 0.5) * 0.021
        A[9] *= 0.68 + 0.54 * x[4]
        q = params(
            p, A.tolist(), 0.34 + 0.44 * x[5], 0.15 + 0.81 * x[6], 1.6 + 2.35 * x[7], -0.26 + 1.6 * x[8]
        )
        q["rasterLighting"][2] = 0.44 + 0.56 * x[9]
        q["rasterBoard"][3] *= 0.87 + 0.26 * x[10]
        yield f"fit-{j:02d}", q


def test():
    cfg = Config(robot=True, cameras=(K,), chess=False)
    r = Raster(cfg, "soft", False)
    r.rig = {K: rig}
    r.make([*records(cfg, {}), *extras()])
    c8 = Config(robot=True, cameras=("wrist", K), chess=True)
    s = objects(c8, {})
    links = last(fk(Q0, 0))
    cams = cameras(links)
    v = Raster(c8, "soft", False)
    v.reset(s)
    px, ok = maps()
    real = sample(px, "real")
    known = np.flatnonzero(train)
    i = np.unique(np.r_[known[::8], known[np.argsort([frames[j]["q1_deg"] for j in known])[::15]]])
    g = [motion(j) for j in i]
    A = real[i]
    P = px[i]
    valid = ok[i]
    truth, obs = summarize(P, valid, A)
    assert not hold[i].any()
    ref8 = {k: img(ATLAS / "outputs/Four" / f"{k}-real.png") for k in c8.cameras}

    def assess(name, f):
        r.ctx.__enter__()
        r.lighting(f)
        signals = []
        for j, (link, T, spec) in enumerate(g):
            raw = r.capture(link, T, spec)[0][K][:, :, :3]
            z = cv.remap(raw, warp, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            signals.append(np.median(cv.remap(z, P[j], None, cv.INTER_LINEAR), axis=1))
        sim = np.stack(signals)
        pred, norm = summarize(P, valid, sim)
        center = np.linalg.norm(pred[:, :2] - truth[:, :2], axis=1)
        widths = abs(pred[:, 4:6] - truth[:, 4:6])
        profile = np.nanmean(abs(obs - norm))
        peak = abs(pred[:, 8] - truth[:, 8]).mean()
        v.ctx.__enter__()
        v.lighting(f)
        raw = v.capture(links, cams, s)[0]
        scores = {k: grade(k, x, False)[-1] for k, x in raw.items()}
        s8 = np.mean([a["obj"] + 0.12 * a["cells"] + 0.13 * a["dark_profile"] for a in scores.values()])
        score = center.mean() + 0.14 * widths.mean() + 0.056 * peak + 24.0 * profile + 1.52 * s8
        return plain(
            dict(
                name=name,
                score=score,
                center_mm=center.mean(),
                width_mm=widths.mean(0),
                abs_profile=profile,
                peak=peak,
                plate=scores,
                p=f,
                s8=s8,
            )
        )

    runs = []
    try:
        for j, (name, p) in enumerate(candidates()):
            res = assess(name, p)
            runs.append(res)
            if j % 10 == 0 or res["score"] <= min(row["score"] for row in runs):
                print(
                    name,
                    np.round([res[k] for k in ["score", "center_mm", "abs_profile", "peak", "s8"]], 3),
                    "width",
                    np.round(res["width_mm"], 2),
                    flush=True,
                )
        runs.sort(key=lambda t: t["score"])
        write(Q / "selection.json", dict(train=i.tolist(), ranked=runs))
    finally:
        r.close()
        v.close()


if __name__ == "__main__":
    test()
