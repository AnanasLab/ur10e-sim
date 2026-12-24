from tools.glfit import *
from sorbonne.native import Native
from sorbonne.mjlight import apply
from sorbonne.light import light
from scipy.stats import qmc

output = F / "mjfit"


def params():
    # Physical light positions as fitted on the accelerated path. Adapt native intensity and material response.
    bounds = dict(
        base=(0.28, 0.512),
        reflection=(0.105, 0.385),
        floorShine=(0.006, 0.095),
        wood=(0.115, 0.46),
        alpha=(0.218, 0.39),
        sharp=(0.52, 0.998),
        short=(0.21, 0.58),
        frost=(0.19, 0.56),
        clear=(0.018, 0.12),
        piece=(0.073, 0.272),
        back=(0.54, 0.99),
        key=(0.019, 0.039),
        second=(0.014, 0.042),
        minor=(0.006, 0.027),
        sun=(0.65, 1.31),
        head=(0.054, 0.185),
        ambient=(0.24, 0.48),
        ledDiffuse=(0.025, 0.206),
        ledSpec=(0.075, 0.38),
    )
    for j, x in enumerate(qmc.Halton(len(bounds), seed=87718).random(162)):
        p = {k: float(a + v * (b - a)) for (k, (a, b)), v in zip(bounds.items(), x)}
        yield f"fit-{j:03d}", p


def search():
    c = Config(engine="mujoco", chess=True, quality="mj")
    specs = objects(c, {})
    links = last(fk(Q0, 0))
    cams = cameras(links)
    L = light("raster")["lights"]
    targets = {(k, led): real(k, ON if led else OFF) for k in C for led in (False, True)}
    output.mkdir(exist_ok=True, parents=True)
    scores = []

    def measure(v, ids, tag, p, led, save=False):
        if p:
            apply(v.m, p, L, led, ids)
        raw, dt = v.capture(links, cams, specs)
        obj = []
        levels = {}
        for k, r in raw.items():
            ref = targets[k, led]
            b, u, s = grade(k, r, led)
            z = panel_score(b, ref, k)
            s.update(panel=z["panels"], spread=z["std"], rectangle=z["rect"], mae=mae(b, ref))
            a = (
                s["obj"]
                + 0.119 * s["panel"]
                + 0.04 * s["spread"]
                + 0.055 * s["rectangle"]
                + 0.094 * s["mae"]
            )
            if k == "wrist" and led:
                s["reflected"] = marker(b).tolist()
                a += float(abs(marker(b) - marker(ref)) @ [0.041, 2.1])
            if not led and k in ("left", "right"):
                s["reflected"] = residual(b, ref, k)
                a += 1.3 * s["reflected"]["relative_area_error"]
            if save:
                put(output / tag / (k + ".png"), b)
                put(output / tag / (k + "-raw.png"), r)
            obj.append(a)
            levels[k] = s
        total = float(np.dot(obj, [0.35, 0.30, 0.18, 0.17]))
        if save or tag.endswith("0"):
            print(tag, round(total, 3), [round(s["obj"], 2) for s in levels.values()], flush=True)
        return dict(tag=tag, obj=total, p=p, scores=levels)

    for led in (False, True):
        v = Native(c, c.quality, led)
        try:
            v.reset(specs)
            ids = [(i, v.m.material(i).name) for i in range(v.m.nmat)]
            measure(v, ids, "initial-" + str(int(led)), None, led, True)
            if not led:
                scores = [measure(v, ids, k, p, led) for k, p in params()]
                scores.sort(key=lambda x: x["obj"])
                write(output / "off.json", scores)
                measure(v, ids, "best-0", scores[0]["p"], led, True)
            else:
                test = []
                for idx, g in enumerate(scores[:8]):
                    for j, y in enumerate([0.061, 0.116, 0.166]):
                        p = dict(g["p"], ledDiffuse=y)
                        r = measure(v, ids, f"led-{idx}-{j}", p, True)
                        test.append(dict(off=g, on=r, value=0.59 * g["obj"] + 0.41 * r["obj"]))
                test.sort(key=lambda x: x["value"])
                write(output / "on.json", test)
                best = test[0]["on"]["p"]
                write(output / "best.json", best)
                measure(v, ids, "best-1", best, led, True)
        finally:
            v.close()
    v = Native(c, c.quality, False)
    try:
        v.reset(specs)
        ids = [(i, v.m.material(i).name) for i in range(v.m.nmat)]
        measure(v, ids, "best-0", best, False, True)
    finally:
        v.close()
    for k in C:
        tiles = []
        labels = []
        for led in (False, True):
            for tag, a in [
                ("real", targets[k, led]),
                ("first", img(F / "mj3" / ("mj-on" if led else "mj-off") / (k + ".png"))),
                ("best", img(output / ("best-" + str(int(led))) / (k + ".png"))),
            ]:
                tiles.append(a)
                labels.append(tag)
        montage(tiles, labels, output / (k + ".jpg"), 3, 220 if k in C[:2] else 292, 390)


if __name__ == "__main__":
    search()
