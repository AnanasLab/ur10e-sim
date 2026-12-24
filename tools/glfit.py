"""Material and rectangular source calibration using raw responses at the two training poses."""

from tools.grade import *
from tools.coatings import panel_score
from tools.floorlamp import residual
from sorbonne.gl import Raster
from scipy.stats import qmc
from copy import deepcopy
import sys, time

D = F / "glfit"


def bases():
    f = read(F / "analytic.json")["lights"]
    p = read(F / "floorlamp/candidates.json")[0]["params"]
    f.update(
        rasterLighting=[0.375, 0.65, 0.68, 0.276],
        rasterAcrylic=[0.91, 0.039, 0.41, 0.42],
        rasterBoard=[1.11, 1.24, 1.025, 0.61],
        rasterSpec=[0.57, 0.82, 0.39, 0.148],
        rasterLED=[0.18, 0.39, 1.32, 0.82],
        rasterMaterial=[0.35, 0.27, 0.017, 1.08],
        rasterRoom=[0.72, 0.72, 0.72, 0.67],
        ledPoints=p["ledPoints"],
    )
    f["lights"][4][0:5] = p["lights"][4][:5]
    f["lights"][4][5] = p["lights"][4][5] * 0.207
    return f


def initial():
    f = bases()
    yield "initial", f
    a = read(F / "rtx_fit.json")["lights"]
    for i, pt in enumerate(qmc.Halton(17, seed=7139).random(128)):
        p = deepcopy(f)
        x = pt.tolist()
        p["rough"] = 0.18 + 0.123 * x[0]
        p["rasterLighting"] = [
            0.26 + 0.26 * x[1],
            0.46 + 0.33 * x[2],
            0.54 + 0.42 * x[3],
            0.19 + 0.166 * x[4],
        ]
        p["rasterAcrylic"] = [
            0.76 + 0.19 * x[5],
            0.016 + 0.069 * x[6],
            0.23 + 0.46 * x[7],
            0.24 + 0.38 * x[8],
        ]
        p["rasterBoard"] = [1 + 0.17 * x[9], 1.09 + 0.26 * x[9], 0.92 + 0.19 * x[9], 0.39 + 0.5 * x[10]]
        p["rasterSpec"] = [0.4 + 0.68 * x[11], 0.34 + 0.85 * x[12], 0.29, 0.055 + 0.22 * x[13]]
        p["rasterMaterial"] = [0.24 + 0.35 * x[14], 0.2, 0.005 + 0.036 * x[15], 1.05]
        for j in (0, 1):
            p["lights"][j][0:2] = (
                x[16] * np.array(a[j][:2]) + (1.0 - x[16]) * np.array(p["lights"][j][:2])
            ).tolist()
        yield f"fit-{i:03d}", p


def refine(seed, count=80):
    rng = np.random.default_rng(1333)
    for i in range(count):
        p = deepcopy(seed[i % len(seed)]["p"])
        for j in (0, 1):
            for m, sd in enumerate([0.059, 0.072, 0.0, 0.062, 0.085, 0.068]):
                p["lights"][j][m] += float(rng.normal() * sd * (p["lights"][j][m] if m == 5 else 1))
        for k, sd in [
            ("rasterBoard", [0.04, 0.04, 0.05, 0.058]),
            ("rasterLighting", [0.035, 0.037, 0.015, 0.028]),
            ("rasterMaterial", [0.053, 0.023, 0.004, 0.067]),
            ("rasterAcrylic", [0.033, 0.007, 0.033, 0.036]),
        ]:
            p[k] = np.clip(rng.normal(p[k], sd), 0.001, 1.6).tolist()
        p["rasterAcrylic"][0] = min(0.986, p["rasterAcrylic"][0])
        p["rough"] += float(0.013 * rng.normal())
        yield f"polish-{i:03d}", p


def marker(a):
    pixels = a[176:250, 465:565].min(2)
    return np.array(
        [
            np.mean(np.max(pixels, axis=0) - np.percentile(pixels, 30, axis=0)),
            np.mean(np.sum(pixels > 200, axis=0)),
        ]
    )


def led_choices(seeds):
    for i, pt in enumerate(qmc.Halton(3, seed=55871).random(42)):
        p = deepcopy(seeds[i % len(seeds)]["p"])
        x = pt.tolist()
        p["rasterLED"] = [0.05 + 0.33 * x[0], 0.17 + 0.59 * x[1], 0.67 + 1.55 * x[2], 0.86]
        yield f"led-{i:03d}", p, seeds[i % len(seeds)]


def run():
    D.mkdir(parents=True, exist_ok=True)
    links = last(fk(Q0, 0))
    cams = cameras(links)
    c = Config(engine="mujoco", quality="soft", chess=True)
    ss = objects(c, {})
    r = Raster(c, c.quality, False)
    r.reset(ss)
    targets = {(k, led): real(k, ON if led else OFF) for k in C for led in (False, True)}

    def one(tag, p, led=False, save=False):
        r.program["led"].value = led
        r.lighting(p)
        frames = r.capture(links, cams, ss)[0]
        scores = {}
        obj = []
        res = {}
        for k, a in frames.items():
            b, lut, s = grade(k, a, led)
            scores[k] = s
            reference = targets[k, led]
            z = panel_score(b, reference, k)
            s.update(panel=z["panels"], spread=z["std"], rectangle=z["rect"], mae=mae(b, reference))
            base = (
                s["obj"]
                + 0.119 * s["panel"]
                + 0.04 * s["spread"]
                + 0.055 * s["rectangle"]
                + 0.094 * s["mae"]
            )
            if k == "wrist" and led:
                s["reflected"] = marker(b).tolist()
                base += float(abs(marker(b) - marker(reference)) @ [0.041, 2.1])
            if not led and k in ("left", "right"):
                s["reflected"] = residual(b, reference, k)
                base += 1.3 * s["reflected"]["relative_area_error"]
            obj.append(base)
            if save:
                put(D / tag / (k + ".png"), b)
                put(D / tag / (k + "-raw.png"), a[:, :, :3])
        total = float(np.dot(obj, [0.35, 0.30, 0.18, 0.17]))
        if save or tag.endswith("0"):
            print(tag, round(total, 3), [round(s["obj"], 2) for s in scores.values()], flush=True)
        return dict(tag=tag, obj=total, p=p, scores=scores)

    key = lambda x: x["obj"]
    try:
        results = [one(k, p, save=k == "initial") for k, p in initial()]
        results += [one(k, p) for k, p in refine(sorted(results, key=key)[:6])]
        results.sort(key=key)
        write(D / "off.json", results)
        lit = []
        for tag, p, off in led_choices(results[:4]):
            s = one(tag, p, True)
            lit.append(dict(off=off, on=s, value=off["obj"] * 0.62 + s["obj"] * 0.38))
        lit.sort(key=lambda x: x["value"])
        write(D / "led.json", lit)
        p = lit[0]["on"]["p"]
        write(D / "best.json", p)
        for led in (False, True):
            one("new-" + str(int(led)), p, led, True)
        for k in C:
            tiles = []
            labels = []
            for led in (False, True):
                for tag, a in [
                    ("real", targets[k, led]),
                    ("first", img(F / "gl2" / ("soft-on" if led else "soft-off") / (k + ".png"))),
                    ("best", img(D / ("new-" + str(int(led))) / (k + ".png"))),
                ]:
                    tiles.append(a)
                    labels.append(tag)
            montage(tiles, labels, D / (k + ".jpg"), 3, 220 if k in C[:2] else 292, 390)
        print(p)
    finally:
        r.close()


if __name__ == "__main__":
    run()
