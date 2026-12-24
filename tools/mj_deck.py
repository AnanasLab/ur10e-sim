"""Photometric ablation of the native mirror vs support shadow on the same physical deck."""

from tools.diffuser_search import Fit, TRAIN, local, obj
from tools.studio_fit import *
from tools import studio_fit as base
from sorbonne import plate
from sorbonne.mjlight import parameters, apply
from sorbonne.native import Native, make

P = F / "mj-deck"
base.D = P / "sweep"


class MJ(Fit):
    def __init__(self):
        self.mode = "mj"
        self.r = None
        self.cache = {}
        self.q = {g: public(CASES[g]) for g in TRAIN}
        self.refs = {(k, g): img(self.q[g]["folder"] / (k + ".png")) for g in TRAIN for k in C}
        self.masks = {(k, g): load(g, k)[0] for g in TRAIN for k in C}
        self.material_test = local

    def test(self, tag, p, led=False, save=False):
        g = TRAIN[int(led)]
        q = self.q[g]
        items = q["specs"]
        # Display only variations in material and light at the original training pose.
        key = bool(p.get("panels")), led, bool(p.get("plateTone"))
        if key not in self.cache:
            c = Config(chess=True, quality="mj", led=led)
            r = Native(c, "mj", led)
            r.load(make(c, items, params_mj=p))
            ids = [(k, r.m.material(k).name) for k in range(r.m.nmat)]
            a, b, *_ = plate.support()
            d = plate.distance(items, a, b)
            self.cache[key] = r, ids, d
        r, ids, d = self.cache[key]
        apply(r.m, p, p["lights"], led, ids)
        if p.get("plateTone"):
            plate.upload(r, plate.pixels(items, p["plateTone"], d))
        frames, timer = r.capture(q["links"], q["cams"], items)
        u = self.measure(frames, tag, p, led, save)
        u["score"] = obj(u) + 0.04 * np.mean([v["room"] for k, v in u["scores"].items() if k in C[2:]])
        return u

    def close(self):
        for r, _, _ in self.cache.values():
            r.close()


def variant(p):
    for k in ("plateTone", "panels", "roomProfile"):
        p.pop(k, None)
    yield "previous", p
    profile = read(F / "residual/mj/ranked.json")[0]["profile"]
    base = dict(p, roomProfile=profile)
    yield "prior", base
    panels = read(F / "ceiling/chosen.json")["studioDiffusers"]
    for direct in (True, False):
        b = dict(
            base,
            plateTone=[0.882, 0.078, 0.09, 0.19, 0.52, 0.014, 0.025],
            base=min(0.96, base["base"] * 1.14),
        )
        if direct:
            b["panels"] = panels
        name = "new" if direct else "old"
        yield name, b
        for i, x in enumerate(qmc.Halton(16, seed=49053).random(76).tolist()):
            p = deepcopy(b)
            p["plateTone"] = [
                0.76 + 0.145 * x[0],
                0.035 + 0.165 * x[1],
                0.017 + 0.143 * x[2],
                0.04 + 0.39 * x[3],
                0.19 + 0.65 * x[4],
                0.006 + 0.026 * x[5],
                -0.098 + 0.23 * x[6],
            ]
            p["reflection"] = 0.061 + 0.28 * x[7]
            p["floorShine"] = 0.006 + 0.21 * x[8]
            p["base"] *= 0.876 + 0.32 * x[9]
            p["short"] = 0.23 + 0.46 * x[10]
            p["frost"] = 0.23 + 0.52 * x[11]
            p["clear"] = 0.012 + 0.075 * x[12]
            p["ledDiffuse"] = base["ledDiffuse"] * (0.62 + 1.6 * x[13])
            p["ledSpec"] = base["ledSpec"] * (0.52 + 1.34 * x[14])
            p["piece"] = 0.035 + 0.29 * x[15]
            yield f"{name}-{i:03d}", p


def search():
    P.mkdir(exist_ok=True, parents=True)
    s = MJ()
    scores = []
    try:
        # Keep at most three native contexts. The other illumination condition is separate.
        for tag, p in variant(parameters()):
            z = s.test(tag, p, False, "-" not in tag)
            scores.append(z)
        scores.sort(key=lambda q: q["score"])
        write(P / "off.json", plain(scores))
        s.close()
        s.cache = {}
        short = []
        for kind in ["new", "old"]:
            short.extend([a for a in scores if a["tag"].startswith(kind + "-")][:16])
        short.extend([a for a in scores if "-" not in a["tag"]])
        for off in short:
            on = s.test(off["tag"], off["p"], True, "-" not in off["tag"])
            off["paired"] = on
            off["metric"] = 0.5 * (off["score"] + on["score"])
        short.sort(key=lambda q: q["metric"])
        write(P / "joint.json", plain(short))
        best = short[0]
        write(P / "chosen.json", best["p"])
        for z in [a for a in short if "-" not in a["tag"] or a["tag"] == best["tag"]]:
            print(
                "result",
                z["tag"],
                round(z["metric"], 3),
                [round(a["scores"]["wrist"]["peak"], 3) for a in [z, z["paired"]]],
            )
        for led in (True, False):
            if not led:
                s.close()
                s.cache = {}
            s.test("chosen", best["p"], led, True)
        for k in C:
            tiles = []
            labels = []
            for g, on in zip(TRAIN, ("off", "on")):
                tiles.append(s.refs[k, g])
                labels.append("reference " + on)
                for name in ("previous", "new", "chosen"):
                    tiles.append(img(base.D / name / on / (k + ".png")))
                    labels.append(name)
            montage(tiles, labels, P / (k + ".jpg"), 4, 238 if k in C[:2] else 312, 420)
    finally:
        s.close()


if __name__ == "__main__":
    search()
