"""Transparent surface fit with separate transmission and diffusion on each PMMA type."""

from tools.surfaces import *
from sorbonne.render import Ray
from copy import deepcopy

HOME = DEST / "rtx"


def options():
    p = light()
    yield "current", p
    for i, rough in enumerate((0.018, 0.062, 0.105, 0.174, 0.26, 0.34)):
        for mode in ("short", "frost", "both"):
            q = dict(p)
            if mode != "frost":
                q.update(short_rough=rough)
            if mode != "short":
                q.update(frost=rough)
            yield f"rough-{mode}-{i}", q
    for i, w in enumerate((0.08, 0.22, 0.46, 0.74, 0.92, 1.0)):
        for thin in (False, True):
            yield (
                f"weight-{i}-{int(thin)}",
                dict(
                    p, guard_trans=w, wall_trans=w, thin_frost=thin, thin_short=thin, short_rough=0.057
                ),
            )
    for i, x in enumerate(qmc.Halton(17, seed=1489).random(108).tolist()):
        # One appearance across both lamps. The zero-thickness shader flag
        # concerns internal ray counting only. Physical thickness stays fixed.
        params = dict(
            p,
            thin_frost=x[0] > 0.25,
            thin_short=x[1] > 0.22,
            short_rough=0.015 + 0.138 * x[2] ** 1.5,
            frost=0.015 + 0.162 * x[3] ** 1.5,
            glass=0.016 + 0.050 * x[4],
            guard_trans=0.38 + 0.61 * x[5],
            wall_trans=0.48 + 0.51 * x[6],
            short_diffuse=0.52 + 0.48 * x[7],
            frost_diffuse=0.53 + 0.47 * x[8],
            short_weight=0.39 + 0.61 * x[9],
            frost_weight=0.29 + 0.71 * x[10],
            clear_trans=0.83 + 0.17 * x[11],
            thin_clear=x[12] > 0.16,
        )
        for key, d in [("short", x[13]), ("wall", x[14])]:
            params[key] = (np.array([0.50, 0.565, 0.64]) * (0.61 + 0.82 * d)).tolist()
        for key, d in [("short_through", x[15]), ("frost_through", x[16])]:
            params[key] = (np.array([0.85, 0.915, 0.985]) * (0.524 + 0.47 * d)).tolist()
        yield f"v{i:03d}", params


def trial(led, recipes, label, steps, save=False, bounces=10, spec=10):
    c = Config(engine="isaac", quality="rtx-now", chess=True, led=led)
    test = Regions(c.quality, led)
    q = test.q
    results = {}
    side = "on" if led else "off"
    r = Ray(c, c.quality, led)
    try:
        r.reset(q["specs"])
        r.capture(q["links"], q["cams"], q["specs"])
        r.kit.call("gfx_bounces", bounces, spec, True)
        for name, p in recipes:
            folder = HOME / label / name / side
            if (folder / "scores.json").is_file():
                results[name] = read(folder / "scores.json")
                continue
            raw = r.kit.call("gfx_configure", p, led, steps)
            out = test.score(raw, folder if save else None)
            folder.mkdir(exist_ok=True, parents=True)
            out["value"] = objective(out)
            line(label + "/" + side + "/" + name, out)
            results[name] = out
            write(folder / "scores.json", plain(out))
    finally:
        r.close()
    return results


def select(recipes, label, steps, save=False, bounces=10, spec=10):
    A = trial(False, recipes, label, steps, save, bounces, spec)
    B = trial(True, recipes, label, steps, save, bounces, spec)
    items = []
    for name, p in recipes:
        mu = merge(A[name]["avg"], B[name]["avg"])
        s = 0.5 * (A[name]["value"] + B[name]["value"])
        items.append(dict(name=name, p=p, avg=mu, value=s, off=A[name], on=B[name]))
    items.sort(key=lambda t: t["value"])
    write(HOME / label / "ranking.json", plain(items))
    line("best " + items[0]["name"], items[0])
    line("previous", next(x for x in items if x["name"] == "current"))
    if save:
        compare(HOME / label, ["current", items[0]["name"]])
    return items


def search():
    recipes = list(options())
    a = select(recipes, "first", 5)
    best = a[:6]
    for k in ("dev", "walls", "center", "strip"):
        best.append(min(a, key=lambda x: x["avg"][k]))
    short = dict([(v["name"], v["p"]) for v in best] + [recipes[0]])
    b = select(list(short.items()), "steady", 16, True)
    c = select(list(short.items()), "limited", 12, True, 10, 3)
    combined = [
        dict(
            name=z["name"],
            p=z["p"],
            loss=0.5 * (z["value"] + next(r["value"] for r in c if r["name"] == z["name"])),
        )
        for z in b
    ]
    combined.sort(key=lambda x: x["loss"])
    write(HOME / "selection.json", plain(combined))
    print("selected", [(z["name"], round(z["loss"], 2)) for z in combined])


if __name__ == "__main__":
    search()
