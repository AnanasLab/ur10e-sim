"""Bracket shadows on fixed panels. Train on one ON and one OFF capture."""

from tools.shield_fields import *
from tools import rtx_panels as driver

D = DEST / "aperture3"
driver.HOME = D


def recipe(base, x, tag):
    a = x.copy()
    p = dict(base)
    col = np.array(p["short"]) * (1 + 0.54 * a[4])
    wall = np.array(p["wall"]) * (1 + 0.39 * a[5])
    par = dict(
        blur=(0.4, 0.61, 0.8, 1.0, 1.22)[int(5 * a[0])],
        gain=0.54 + 0.459 * a[1] ** 0.56,
        cavity=0.025 + 0.37 * a[2],
        shift=0.98 + 0.14 * a[3],
        diffuse=dict(short=col.tolist(), wall=wall.tolist()),
    )
    p["shield"] = build(**par, tag=tag)
    p["shadow_field"] = par
    if a[6] > 0.19:
        p.update(
            short_rough=0.153 + 0.313 * a[7],
            frost=0.028 + 0.365 * a[8],
            guard_trans=0.27 + 0.51 * a[9],
            wall_trans=0.53 + 0.42 * a[10],
            short_weight=0.47 + 0.53 * a[11],
            frost_weight=0.45 + 0.55 * a[12],
        )
    return p


def train():
    p = light()
    recipes = [("current", dict(p, shield={}))]
    for b in [0.4, 0.61, 0.8, 1.0, 1.22]:
        for g in [0.84, 0.995]:
            tag = "base%d-%d" % (100 * b, 100 * g)
            args = dict(blur=b, gain=g, cavity=0.12, shift=1.35)
            recipes.append((tag, dict(p, shield=build(**args, tag=tag), shadow_field=args)))
    for i, x in enumerate(qmc.Halton(13, seed=431).random(94).tolist()):
        tag = f"h{i:03d}"
        recipes.append((tag, recipe(p, x, tag)))
    a = driver.select(recipes, "train", 6)
    best = a[:8] + [min(a, key=lambda x: x["avg"][k]) for k in ("dev", "walls", "center", "strip")]
    candidates = list(dict([(v["name"], v["p"]) for v in best] + [recipes[0]]).items())
    runs = [
        driver.select(candidates, label, 20, True, b, s)
        for label, b, s in [("full", 10, 10), ("live", 10, 3), ("sync", 5, 5)]
    ]
    scores = [
        dict(
            name=z["name"],
            p=z["p"],
            loss=np.mean([next(r["value"] for r in rows if r["name"] == z["name"]) for rows in runs]),
        )
        for z in runs[0]
    ]
    scores.sort(key=lambda x: x["loss"])
    write(D / "selection.json", plain(scores))
    for label, rows in zip(("full", "live", "sync"), runs):
        for rec in (scores[0]["name"], "current"):
            line(label + "/" + rec, next(r for r in rows if r["name"] == rec))
        compare(D / label, ["current", scores[0]["name"]])
    print("chosen", scores[0]["name"], scores[0]["loss"])


if __name__ == "__main__":
    train()
