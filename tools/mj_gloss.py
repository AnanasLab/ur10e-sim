"""Calibrate moving highlights for MuJoCo's native fixed-function specular material."""

from tools.specular import *
from tools.grade import grade
from sorbonne.native import Native, make
from sorbonne.mjlight import apply
from scipy.stats import qmc
from copy import deepcopy

dest = F / "mj-gloss"
dest.mkdir(exist_ok=True)


def variants():
    p = read(F / "mjfit/best.json")
    old = read(F / "glfit/best.json")["lights"]
    p.update(lights=old)
    yield "v1", p
    for i, x in enumerate(qmc.Halton(11, seed=663).random(138)):
        a = deepcopy(p)
        d = x.tolist()
        L = a["lights"]
        L[1][0] = -0.33 + 0.345 * d[0]
        L[1][1] = -3.37 + 0.72 * d[1]
        L[1][2] = 2.05 + 0.24 * d[2]
        L[1][5] = 21.0 + 18 * d[3]
        a["sharp"] = 0.19 + 0.81 * d[4]
        a["alpha"] = 0.135 + 0.26 * d[5]
        a["second"] = 0.018 + 0.043 * d[6]
        a["wood"] = 0.145 + 0.11 * d[7]
        L[0][0] = -0.215 + 0.14 * d[8]
        L[0][1] = -0.984 + 0.11 * (d[9] - 0.5)
        a["key"] = 0.021 + 0.019 * d[10]
        yield f"fit{i:03d}", a


def prepare(m, p):
    L = p["lights"]
    for i, z in enumerate(L):
        m.light_pos[i] = z[:3]
        v = at_table() - z[:3]
        m.light_dir[i] = v / np.linalg.norm(v)
        m.geom("active_panel_" + str(i)).pos[:] = np.array(z[:3]) + [0.0, 0.0, 0.016]
    apply(m, p, L, False, [(i, m.material(i).name) for i in range(m.nmat)])


def run():
    c = Config(robot=True, cameras=(K,), quality="mj")
    v = Native(c, "mj", False)
    v.rig = {K: rig}
    v.load(make(c, motion(0)[-1], [*records(c, {}), *extras()]))
    cfg = Config(robot=True, chess=True, cameras=C[:2], quality="mj")
    state = objects(cfg, {})
    links = last(fk(Q0, 0))
    cams = cameras(links)
    w = Native(cfg, "mj", False)
    w.reset(state)
    px, ok = maps()
    known = np.flatnonzero(train)
    i = np.unique(np.r_[known[::12], known[np.argsort([frames[j]["q1_deg"] for j in known])[::21]]])
    g = [motion(j) for j in i]
    A = sample(px, "real")[i]
    P = px[i]
    valid = ok[i]
    truth, obs = summarize(P, valid, A)
    assert not hold[i].any()

    def evaluate(name, p):
        prepare(v.m, p)
        prepare(w.m, p)
        signals = []
        for j, args in enumerate(g):
            raw = v.capture(*args)[0][K]
            z = cv.remap(raw, warp, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            signals.append(np.median(cv.remap(z, P[j], None, cv.INTER_LINEAR), axis=1))
        sim = np.stack(signals)
        pred, norm = summarize(P, valid, sim)
        center = np.linalg.norm(pred[:, :2] - truth[:, :2], axis=1)
        widths = abs(pred[:, 4:6] - truth[:, 4:6])
        profile = np.nanmean(abs(obs - norm))
        peak = abs(pred[:, 8] - truth[:, 8]).mean()
        raw = w.capture(links, cams, state)[0]
        s = {k: grade(k, x, False)[-1] for k, x in raw.items()}
        s8 = np.mean([a["obj"] + 0.12 * a["cells"] + 0.13 * a["dark_profile"] for a in s.values()])
        score = center.mean() + 0.18 * widths.mean() + 0.11 * peak + 27.0 * profile + 1.67 * s8
        return dict(
            name=name,
            score=score,
            center_mm=center.mean(),
            width_mm=widths.mean(0).tolist(),
            abs_profile=profile,
            peak=peak,
            plate=s,
            p=p,
            s8=s8,
        )

    def score(it):
        runs = []
        for j, (k, p) in enumerate(it):
            res = evaluate(k, p)
            runs.append(res)
            if j % 15 == 0 or res["score"] <= min(row["score"] for row in runs):
                print(
                    k,
                    np.round([res[x] for x in ["score", "center_mm", "abs_profile", "peak", "s8"]], 3),
                    "width",
                    np.round(res["width_mm"], 2),
                    flush=True,
                )
        return sorted(runs, key=lambda t: t["score"])

    def refine(top):
        rng = np.random.default_rng(998)
        for j in range(90):
            q = deepcopy(top[j % 6]["p"])
            for k, sd in [
                ("second", 0.004),
                ("sharp", 0.08),
                ("alpha", 0.021),
                ("key", 0.0022),
                ("wood", 0.013),
            ]:
                q[k] = float(np.clip(q[k] + rng.normal() * sd, 0.005, 1.0))
            L = q["lights"][1]
            L[0] += float(rng.normal() * 0.034)
            L[1] += float(rng.normal() * 0.077)
            yield f"polish{j}", q

    try:
        top = score(variants())
        write(dest / "first.json", top)
        more = score(refine(top))
        scores = sorted(top + more, key=lambda x: x["score"])
        write(dest / "ranked.json", scores)
        print("best", scores[0]["name"])
    finally:
        v.close()
        w.close()


if __name__ == "__main__":
    run()
