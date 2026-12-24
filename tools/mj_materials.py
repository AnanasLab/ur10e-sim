"""Calibrate living room, clock and physical stand finishes in the native renderer."""

from tools.surfaces import *
from sorbonne import plate
from sorbonne.native import Native, make
from sorbonne.mjlight import parameters, apply
from copy import deepcopy

HOME = DEST / "mj"


def mat(color, alpha=1.0, spec=0.08, gloss=0.45, glow=0.0):
    return dict(rgba=[*np.clip(color, 0.0, 1.0), alpha], specular=spec, shininess=gloss, emission=glow)


def designs(n=156):
    yield "current", {}
    for i, x in enumerate(qmc.Halton(27, seed=77411).random(n).tolist()):
        # Single materials for both illumination states.
        p = {}
        p["Acrylic_guards"] = mat(
            np.array([0.468, 0.518, 0.581]) * (0.82 + 0.42 * x[0]),
            0.41 + 0.38 * x[1],
            0.015 + 0.25 * x[2],
            0.53,
            0.014 + 0.066 * x[3],
        )
        p["Frosted_PMMA___long_backing"] = mat(
            np.array([0.497, 0.54, 0.601]) * (0.8 + 0.43 * x[4]),
            0.38 + 0.43 * x[5],
            0.006 + 0.14 * x[6],
            0.44,
            0.02 + 0.12 * x[7],
        )
        p["Clear_PMMA___inner_sheet"] = mat(
            [0.825, 0.88, 0.95], 0.008 + 0.082 * x[8], 0.07 + 0.38 * x[9], 0.71 + 0.28 * x[10]
        )
        p["Zinc"] = mat(
            np.array([1.0, 0.992, 0.96]) * (0.35 + 0.46 * x[11]), 1.0, 0.09 + 0.35 * x[12], 0.67
        )
        p["Fasteners"] = mat(
            np.array([1.0, 0.982, 0.95]) * (0.29 + 0.48 * x[11]), 1.0, 0.125 + 0.4 * x[12], 0.67
        )
        p["Black_brackets"] = mat(
            np.array([0.91, 0.939, 1.0]) * (0.015 + 0.104 * x[13]), 1.0, 0.008 + 0.08 * x[14], 0.50
        )
        p["pale"] = mat(
            np.array([1.0, 0.958, 0.899]) * (0.501 + 0.41 * x[15]),
            1.0,
            0.008 + 0.092 * x[16],
            0.62,
            0.015 + 0.082 * x[17],
        )
        p["burgundy"] = mat(
            np.array([1.0, 0.485, 0.466]) * (0.099 + 0.148 * x[18]), 1.0, 0.025 + 0.097 * x[19], 0.52
        )
        p["screen"] = mat(
            np.array([0.96, 1.0, 0.99]) * (0.73 + 0.27 * x[20]),
            1.0,
            0.003 + 0.09 * x[21],
            0.52,
            0.23 * x[22],
        )
        p["Anodized_aluminium"] = mat(
            np.array([0.96, 0.97, 1.0]) * (0.243 + 0.32 * x[23]), 1.0, 0.07 + 0.28 * x[24], 0.55
        )
        p["LinkGrey"] = mat(
            np.array([0.955, 0.974, 1.0]) * (0.22 + 0.375 * x[25]), 1.0, 0.07 + 0.52 * x[26], 0.68
        )
        yield f"v{i:03d}", dict(surfaces=p)


def rooms():
    for i, x in enumerate(qmc.Halton(3, seed=8844).random(44).tolist()):
        # Balance scanned radiance against real time vertex illumination.
        ratio = 0.21 + 0.71 * x[0]
        hue = np.array([0.96 - 0.10 * x[2], 0.99, 1.0])
        yield f"room{i:03d}", dict(detail=mat(hue * ratio, 1.0, 0.0, 0.05, 1.35 * x[1]))


class Pass:
    def __init__(self, led, builder=None):
        self.led = led
        self.fit = Regions("mj", led)
        q = self.fit.q
        cfg = Config(engine="mujoco", chess=True, quality="mj", led=led)
        p = parameters()
        self.r = r = Native(cfg, "mj", led)
        r.load(make(cfg, q["specs"], params_mj=p) if not builder else builder(cfg, q["specs"]))
        plate.apply(r, q["specs"])
        self.ids = [(k, r.m.material(k).name) for k in range(r.m.nmat)]
        self.reset = {
            k: getattr(r.m, "mat_" + k).copy() for k in ("rgba", "specular", "shininess", "emission")
        }
        self.p = p

    def score(self, param, save=None):
        p = dict(self.p, **param)
        q = self.fit.q
        r = self.r
        r.gl.make_current()
        for key, a in self.reset.items():
            getattr(r.m, "mat_" + key)[:] = a
        apply(r.m, p, p["lights"], self.led, self.ids)
        x, _ = r.capture(q["links"], q["cams"], q["specs"])
        return self.fit.score(x, save)

    def close(self):
        self.r.close()


def sweep():
    HOME.mkdir(exist_ok=True, parents=True)
    stats = []
    try:
        cases = [Pass(False), Pass(True)]

        def joint(name, p, save=False):
            scores = [
                s.score(p, HOME / name / u if save else None) for s, u in zip(cases, ("off", "on"))
            ]
            avg = merge(scores[0]["avg"], scores[1]["avg"])
            r = dict(name=name, p=p, avg=avg, off=scores[0], on=scores[1])
            r["body"] = 0.4 * avg["clock"] + 0.21 * avg["shell"] + 0.39 * avg["rocker"]
            r["env"] = avg["room"] + 0.9 * avg["noise"]
            r["walls"] = objective(r) + 0.14 * avg["metal"]
            r["metal"] = 0.56 * avg["robot"] + 0.32 * avg["metal"] + 0.12 * avg["base"]
            print(
                name,
                np.round(
                    [r[k] for k in ("walls", "body", "env", "metal")]
                    + [
                        avg[k]
                        for k in ("strip", "dev", "real", "render", "clock", "rocker", "room", "noise")
                    ],
                    2,
                ),
                flush=True,
            )
            return r

        for name, p in designs():
            stats.append(joint(name, p, name == "current"))
        for name, p in rooms():
            stats.append(joint(name, p))
        candidates = {}
        chosen = {"surfaces": {}}
        for score, entries in [
            (
                "walls",
                [
                    "Acrylic_guards",
                    "Frosted_PMMA___long_backing",
                    "Clear_PMMA___inner_sheet",
                    "Zinc",
                    "Fasteners",
                    "Black_brackets",
                ],
            ),
            ("body", ["pale", "burgundy", "screen"]),
            ("metal", ["Anodized_aluminium", "LinkGrey"]),
            ("env", []),
        ]:
            pool = [r for r in stats if ("detail" in r["p"]) == (not entries) or not r["p"]]
            top = min(pool, key=lambda r: r[score])
            if not entries:
                chosen.update(top["p"])
            else:
                for n in entries:
                    if n in top["p"].get("surfaces", {}):
                        chosen["surfaces"][n] = top["p"]["surfaces"][n]
            candidates[score] = top["name"]
        b = joint("chosen", chosen, True)
        print(candidates)
        write(HOME / "trials.json", plain(stats))
        write(HOME / "selected.json", plain(dict(candidates=candidates, selected=b, prior=stats[0])))
        compare(HOME, ["current", "chosen"])
    finally:
        for x in cases:
            x.close()


if __name__ == "__main__":
    sweep()
