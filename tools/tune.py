"""Bounded search on the two training groups. Raw samples are resumable. No evaluation groups read."""

from tools.grade import *
from sorbonne.light import reference
from sorbonne.render import Ray
from copy import deepcopy
from scipy.stats import qmc
import itertools, time

root = F / "tune"


def variants(n=80):
    ref = reference()
    f = read(F / "analytic.json")["lights"]
    # Place sources on the inside faces. Keep the zero-thickness area just in front of each housing.
    f["ledPoints"][0][2] = 1.1158
    f["ledPoints"][1][0] = -0.699
    f["ledPoints"][2][0] = 0.6965

    def make(b, x):
        p = deepcopy(b)
        for l in p["lights"]:
            l[5] *= x[0]
        p.update(
            dome=x[1],
            iso=x[2],
            rough=x[3],
            spec=x[4],
            coat=x[5],
            coatRoughness=0.86 * x[3],
            trans=x[6],
            guard_trans=x[7],
            wall_trans=x[8],
        )
        p["lights"][0][5] *= x[9]
        p["lights"][1][5] *= x[10]
        return p

    for j in [16.0, 10.0, 24.0]:
        yield f"isaac-{j}", dict(ref, iso=j)
    yield "orig-iso", ref
    for i, (l, d, e) in enumerate(
        [
            (1, 90000, 12),
            (1, 30000, 16),
            (2, 24000, 16),
            (4, 16000, 12),
            (5, 3000, 10),
            (10, 10000, 5),
            (3, 45000, 10),
        ]
    ):
        yield (
            f"analytic-{i}",
            make(f, [l, d, e, f["rough"], f["spec"], 0.12, 0.92, 0.745, 0.94, 1.0, 1.0]),
        )
    pts = qmc.Halton(11, seed=868).random(n)
    for i, y in enumerate(pts):
        x = (
            np.array([0.7, 3500, 5.0, 0.13, 0.14, 0.02, 0.68, 0.44, 0.53, 0.74, 0.72])
            + np.array([5.5, 84000, 17.0, 0.25, 0.57, 0.35, 0.30, 0.51, 0.45, 0.69, 0.66]) * y
        )
        yield f"batch-{i:03d}", make(f, x.tolist())


def optimise(ray, tag, p, led=False, repeat=6):
    d = root / tag
    d.mkdir(parents=True, exist_ok=True)
    spec = dict(light=p, led=led, repeats=repeat)
    if (d / "score.json").exists() and read(d / "score.json")["params"] == spec:
        return read(d / "score.json")
    raw = ray.kit.call("gfx_configure", p, led, repeat)
    scores = {}
    curves = {}
    for k, a in raw.items():
        b, lut, stats = grade(k, a, led)
        put(d / f"{k}.png", a)
        put(d / f"{k}-graded.png", b)
        scores[k] = stats
        curves[k] = lut.tolist()
    obj = np.average([s["obj"] for s in scores.values()], weights=[0.34, 0.32, 0.17, 0.17])
    result = dict(tag=tag, obj=float(obj), params=spec, camera=scores, curves=curves)
    write(d / "score.json", result)
    print(
        tag,
        round(obj, 3),
        [round(s["obj"], 2) for s in scores.values()],
        [round(s["dark_profile"], 1) for s in scores.values()],
        flush=True,
    )
    return result


def refine(seed, count=34):
    rng = np.random.default_rng(550)
    for i in range(count):
        q = deepcopy(seed[i % len(seed)]["params"]["light"])
        for j in (0, 1):
            delta = (
                rng.normal(size=5)
                * np.array([0.093, 0.103, 0.119, 0.1, 0.18])
                * (1.0 if i < count // 2 else 0.65)
            )
            x, y, z, w, h, p = q["lights"][j]
            q["lights"][j] = [
                x + delta[0],
                y + delta[1],
                z,
                max(0.29, w + delta[2]),
                max(0.29, h + delta[3]),
                p * np.exp(delta[4]),
            ]
        q["rough"] = float(np.clip(q["rough"] + rng.normal() * 0.038, 0.14, 0.4))
        q["coatRoughness"] = q["rough"] * 0.86
        yield f"polish-{i:03d}", q


def run():
    c = Config(engine="isaac", quality="rtx-single", chess=True)
    links = last(fk(Q0, 0))
    cams = cameras(links)
    specs = objects(c, {})
    ray = Ray(c, c.quality, False)
    try:
        ray.reset(specs)
        ray.capture(links, cams, specs)
        results = []
        for tag, p in variants():
            results.append(optimise(ray, tag, p, False))
        key = lambda x: x["obj"]
        seeds = sorted(results, key=key)[:4]
        for tag, p in refine(seeds):
            results.append(optimise(ray, tag, p, False))
        for j, r in enumerate(sorted(results, key=key)[:6]):
            results.append(optimise(ray, "steady-" + str(j), r["params"]["light"], False, 13))
        winners = sorted(results[-6:], key=key)
        best = winners[0]["params"]["light"]
        write(
            root / "ranked.json", [dict(tag=x["tag"], obj=x["obj"]) for x in sorted(results, key=key)]
        )
        write(root / "off_best.json", winners[0])
        print("best", winners[0]["tag"], winners[0]["obj"], best)
        ledres = []
        # Observed U and vertical highlights. Power is relative in renderer units.
        for idx, (pw, width, em) in enumerate(
            itertools.product([7.0e4, 2.0e5, 4.0e5, 7.0e5, 1.3e6], [0.009, 0.014], [32.0, 1400.0])
        ):
            g = dict(best, ledWidth=width, ledERP=pw, ledEmission=em)
            r = optimise(ray, f"on-{idx:03d}", g, True, 8)
            arr = img(root / r["tag"] / "wrist-graded.png")
            gt = real("wrist", ON)

            def marker(a):
                # Bright band relative to environment, in known unoccluded wall area.
                pixels = a[176:250, 465:565].min(2)
                amp = np.mean(np.max(pixels, axis=0) - np.percentile(pixels, 30, axis=0))
                span = np.mean(np.sum(pixels > 200, axis=0))
                return [float(amp), float(span)]

            A = marker(arr)
            Z = marker(gt)
            r["reflection"] = [A, Z]
            r["led_obj"] = r["obj"] + 0.028 * abs(A[0] - Z[0]) + 0.37 * abs(A[1] - Z[1])
            ledres.append(r)
        win = min(ledres, key=lambda x: x["led_obj"])
        print("on", win["tag"], win["led_obj"], win["reflection"])
        write(root / "on_best.json", win)
        write(
            root / "led_ranking.json",
            [dict(tag=x["tag"], value=x["led_obj"], reflection=x["reflection"]) for x in ledres],
        )
        write(F / "rtx_fit.json", win["params"]["light"])
    finally:
        ray.close()


if __name__ == "__main__":
    run()
