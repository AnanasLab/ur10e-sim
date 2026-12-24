"""Two training groups only. Controls change the rendering of existing measured geometry."""

from tools.glfit import marker
from tools.score import *
from tools.coatings import panel_score
from sorbonne.gl import Raster
from sorbonne.light import light
from scipy.stats import qmc
from copy import deepcopy

D = F / "studio"
TRAIN = ("000622", "002259")


def baseline():
    return dict(
        light("raster"),
        studioMirror=True,
        studioWall=[0.69, 0.22, 1.35, 0.20],
        studioBase=[0.928, 0.255, 0.85, 1.30],
        studioOcclusion=[0.68, 0.016, 0.28, 0.22],
        studioFinish=[0.49, 0.68, 0.24, 0.05],
        studioStrip=[0.058, 1.55, 1.65, 0.007],
        studioTint=[0.98, 1.0, 1.02, 1.0],
        studioTrim=[1.0, 1.0, 1.0, 1.0],
    )


def varied(n):
    yield "default", baseline()
    for i, x in enumerate(qmc.Halton(24, seed=71109).random(n).tolist()):
        p = baseline()
        p["studioWall"] = [
            0.44 + 0.50 * x[0],
            0.025 + 0.32 * x[1],
            0.4 + 2.55 * x[2],
            0.03 + 0.64 * x[3],
        ]
        p["studioBase"] = [
            0.865 + 0.132 * x[4],
            0.075 + 0.44 * x[5],
            0.1 + 2.19 * x[6],
            0.73 + 1.27 * x[7],
        ]
        p["studioOcclusion"] = [
            0.36 + 0.56 * x[8],
            0.008 + 0.017 * x[9],
            0.03 + 0.47 * x[10],
            0.05 + 0.43 * x[11],
        ]
        p["rasterLighting"][3] = 0.195 + 0.13 * x[12]
        p["rasterMaterial"][0] = 0.26 + 0.4 * x[13]
        p["rasterMaterial"][1] = 0.1 + 0.68 * x[14]
        p["studioFinish"] = [
            0.37 + 0.53 * x[15],
            0.09 + 0.64 * x[16],
            0.06 + 0.33 * x[16],
            0.16 * x[17],
        ]
        p["studioTint"] = [0.86 + 0.25 * x[18], 1.0, 0.85 + 0.22 * x[19], 0.62 + 0.60 * x[20]]
        p["studioTrim"] = [
            0.84 + 0.43 * x[21],
            0.81 + 0.30 * x[22],
            0.9 + 0.68 * x[23],
            0.78 + 0.36 * x[20],
        ]
        p["rasterRoom"][3] = 0.36 + 0.47 * x[17]
        yield f"fit-{i:03d}", p


def search_lit(entries, n):
    for j, x in enumerate(qmc.Halton(8, seed=343873).random(n).tolist()):
        a = entries[j % len(entries)]
        p = deepcopy(a["p"])
        p["studioStrip"] = [0.24 * x[0], 0.70 + 1.16 * x[1], 0.45 + 2.96 * x[2], 0.003 + 0.007 * x[3]]
        p["rasterLED"] = [
            0.032 + 0.136 * x[4],
            0.11 + 0.34 * x[5],
            1.2 + 1.54 * x[6],
            0.39 + 0.65 * x[7],
        ]
        yield a, f"led-{j:03d}", p


def perturb(entries, n):
    rng = np.random.default_rng(69225)
    for i in range(n):
        best = entries[i % len(entries)]
        p = deepcopy(best["p"])
        for key, sdev in [
            ("studioBase", [0.026, 0.061, 0.18, 0.18]),
            ("studioWall", [0.049, 0.057, 0.14, 0.08]),
            ("studioTint", [0.038, 0.004, 0.046, 0.09]),
            ("studioOcclusion", [0.075, 0.002, 0.033, 0.06]),
            ("rasterMaterial", [0.05, 0.05, 0.002, 0.04]),
            ("rasterLighting", [0.026, 0.024, 0.022, 0.021]),
            ("studioFinish", [0.05, 0.056, 0.033, 0.027]),
            ("studioTrim", [0.05, 0.04, 0.074, 0.046]),
        ]:
            p[key] = np.maximum(rng.normal(p[key], sdev), 0.001).tolist()
        p["studioBase"][0] = min(0.996, p["studioBase"][0])
        p["studioWall"][0] = min(0.95, p["studioWall"][0])
        p["studioOcclusion"][0] = min(0.93, p["studioOcclusion"][0])
        p["studioFinish"][0] = min(0.98, p["studioFinish"][0])
        yield f"fine-{i:03d}", p


class Fit:
    def __init__(self, m):
        self.mode = m
        self.c = Config(chess=True, quality=m)
        self.r = Raster(self.c, m, False)
        self.q = {g: public(CASES[g]) for g in TRAIN}
        self.r.reset(self.q[TRAIN[0]]["specs"])
        self.refs = {(k, g): img(self.q[g]["folder"] / (k + ".png")) for g in TRAIN for k in C}
        self.masks = {(k, g): load(g, k)[0] for g in TRAIN for k in C}

    def test(self, tag, p, led=False, save=False):
        r = self.r
        g = TRAIN[int(led)]
        q = self.q[g]
        r.program["led"].value = led
        r.lighting(p)
        frames, timer = r.capture(q["links"], q["cams"], q["specs"])
        return self.measure(frames, tag, p, led, save)

    def measure(self, frames, tag, p, led, save):
        g = TRAIN[int(led)]
        q = self.q[g]
        summary = {}
        for k in C:
            raw = frames[k]
            x, lut, u = grade(k, raw, led)
            ref = self.refs[k, g]
            m = self.masks[k, g]
            z = panel_score(x, ref, k)

            def loss(mask):
                return np.mean(cv.mean(cv.absdiff(x, ref), mask.astype("u1"))[:3])

            # Projected non-board regions. Do not rank using C/F cells, test views or test masks.
            ring = ring_at_board(q, k, luma(ref), luma(x), m)
            a = dict(
                panel=z["panels"],
                rect=z["rect"],
                spread=z["std"],
                wall=loss((m == 6) | (m == 11)),
                table=loss(m == 5),
                arm=loss((m == 8) | (m == 9)),
                clock=loss(m == 4),
                room=loss(m == 0),
                shadow=ring.get("shadow_mae", 0.0),
                drop=ring.get("drop_render", 0.0),
                prior=u["obj"],
                color=u["DE"],
            )
            if hasattr(self, "material_test"):
                a.update(self.material_test(x, ref, m, k, g))
            a["obj"] = (
                0.33 * a["prior"]
                + 0.11 * a["panel"]
                + 0.075 * a["rect"]
                + 0.10 * a["wall"]
                + 0.14 * a["table"]
                + 0.076 * a["arm"]
                + 0.045 * a["clock"]
                + 0.103 * a["shadow"]
                + 0.021 * a["spread"]
            )
            if k in C[2:] and not led:
                a["lamp"] = residual(x, ref, k)["relative_area_error"]
                a["obj"] += min(a["lamp"], 2.0) * 0.62
            if k == "wrist" and led:
                a["band"] = marker(x).tolist()
                a["obj"] += float(np.abs(marker(x) - marker(ref)) @ [0.035, 1.5])
            summary[k] = a
            if save:
                dest = D / tag / ("on" if led else "off")
                put(dest / (k + ".png"), x)
                put(dest / (k + "-raw.png"), raw[:, :, :3])
        v = sum(z["obj"] * w for w, z in zip([0.32, 0.30, 0.19, 0.19], summary.values()))
        if tag.endswith("0") or save:
            print(
                tag,
                led,
                round(v, 3),
                [
                    round(np.mean([b[j] for b in summary.values()]), 3)
                    for j in ("wall", "table", "shadow", "room")
                ],
                flush=True,
            )
        return plain(dict(tag=tag, obj=v, scores=summary, p=p))

    def close(self):
        self.r.close()


def run():
    D.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    key = lambda a: a["obj"]
    a = Fit("sh3")
    control = [a.test("sh3", light("raster"), on, True) for on in (False, True)]
    a.close()
    write(D / "reference.json", control)
    b = Fit("studio")
    try:
        results = [b.test(tag, p) for tag, p in varied(116)]
        results.sort(key=key)
        write(D / "first.json", results)
        results.extend(b.test(tag, p) for tag, p in perturb(results[:5], 88))
        results.sort(key=key)
        write(D / "off.json", results)
        joined = []
        for old, tag, p in search_lit(results[:6], 84):
            v = b.test(tag, p, True)
            joined.append(
                dict(
                    prior=old["tag"],
                    p=p,
                    off=old["obj"],
                    on=v["obj"],
                    obj=old["obj"] * 0.53 + v["obj"] * 0.47,
                    tag=tag,
                )
            )
        joined.sort(key=key)
        write(D / "joint.json", joined)
        scans = []
        p = joined[0]["p"]
        for name, change in [
            ("selected", {}),
            ("no-mirrors", {"studioMirror": False}),
            ("no-AO", {"studioOcclusion": [0.0, 0.016, 0.0, 0.0]}),
        ]:
            for led in (False, True):
                scans.append(b.test(name, dict(p, **change), led, True))
        write(D / "ablations.json", scans)
        write(D / "selected.json", p)
        for k in C:
            tiles = []
            labels = []
            for g, on in zip(TRAIN, ("off", "on")):
                tiles.append(b.refs[k, g])
                labels.append("reference " + on)
                for name in ("sh3", "selected", "no-mirrors"):
                    tiles.append(img(D / name / on / (k + ".png")))
                    labels.append(name)
            montage(tiles, labels, D / (k + ".jpg"), 4, 276 if k in C[:2] else 345, 460)
        print("selected", joined[0]["tag"], "time", time.monotonic() - t0)
    finally:
        b.close()


if __name__ == "__main__":
    run()
