"""Paired material/light controls. Retain the best operating point for the short and long ray limits."""

from tools.strip import *
from tools.interface import measure
from scipy.stats import qmc
import itertools


def variants(ref, depth):
    p = deepcopy(ref)
    yield "v1", p
    p["ledEmission"] = 250.0
    yield "hot", p
    for i, arr in enumerate(qmc.Halton(14, seed=787).random(53)):
        x = arr.tolist()
        q = deepcopy(p)
        w, h = 0.456 + 0.24 * x[0], 0.094 + 0.07 * x[1]
        z = 1.69 + 0.38 * x[2]
        q["lights"][4] = [
            -0.175 - 0.33 * (z - 1.85) + 0.21 * (x[3] - 0.5),
            0.718 + 0.603 * (z - 1.85) + 0.135 * (x[4] - 0.5),
            z,
            w,
            h,
            18.0 + 96 * x[5],
        ]
        q.update(
            thin_frost=x[6] > 0.29,
            clear_trans=0.86 + 0.14 * x[7],
            wall_trans=0.68 + 0.305 * x[8],
            frost=0.06 + 0.47 * x[9],
            glass=0.013 + 0.036 * x[10],
            short_rough=0.18 + 0.4 * x[11],
            ledEmission=190.0,
            guard_trans=0.59 + 0.28 * x[12],
        )
        if i % 3 == 0:
            q["wall"] = [0.44, 0.52, 0.62]
            q["short"] = [0.41, 0.48, 0.55]
        q["dome"] = 42000.0 + 17790.0 * x[13]
        yield f"boost-{i}", q


def ranking(r, d):
    result = r["total"]
    metrics = {}
    for k in C[2:]:
        a = img(d / r["tag"] / (k + ".png"))
        z = measure(k, a)
        p = measure(k, real(k))
        result += 0.013 * abs(z["contrast"] - p["contrast"]) + 0.008 * abs(z["core"] - p["core"])
        metrics[k] = z
    return dict(tag=r["tag"], p=r["p"], score=result, original=r["total"], spreads=metrics)


def main():
    dst = F / "rtx-final"
    dst.mkdir(exist_ok=True)
    cfg = Config(engine="isaac", quality="rtx-single", chess=True)
    links = last(fk(Q0, 0))
    cams = cameras(links)
    specs = objects(cfg, {})
    ray = Ray(cfg, cfg.quality, False)
    try:
        ray.reset(specs)
        ray.capture(links, cams, specs)
        base = read(F / "floorlamp/candidates.json")[0]["params"]
        all = []
        for depth, spec in [(4, 4), (10, 10), (10, 3)]:
            root = dst / f"limit{depth}-{spec}"
            root.mkdir(exist_ok=True)
            ray.kit.call("gfx_bounces", depth, spec, True)
            partial = []
            for tag, p in variants(base, depth):
                if spec == 3 and tag.startswith("boost"):
                    continue
                r = trial(ray, p, False, tag, root, 7)
                partial.append(ranking(r, root))
            partial.sort(key=lambda r: r["score"])
            write(root / "ranking.json", partial)
            keep = partial[:5] + [r for r in partial[5:] if r["tag"] == "v1"]
            for r in keep:
                a = ranking(trial(ray, r["p"], False, "final-" + r["tag"], root, 16), root)
                on = []
                for e in [32.0] if r["tag"] == "v1" else [128.0, 352.0]:
                    s = ranking(
                        trial(
                            ray,
                            dict(r["p"], ledEmission=e),
                            True,
                            "lit-" + r["tag"] + "-" + str(int(e)),
                            root,
                            14,
                        ),
                        root,
                    )
                    on.append(s)
                b = min(on, key=lambda x: x["score"])
                all.append(
                    dict(
                        name=root.name + " / " + r["tag"],
                        score=(a["score"] + b["score"]) * 0.5,
                        p=b["p"],
                        depth=depth,
                        spec=spec,
                        off=a,
                        on=b,
                        root=root.name,
                    )
                )
        all.sort(key=lambda r: r["score"])
        write(dst / "selection.json", all)
        print([(r["name"], round(r["score"], 2)) for r in all])
        winners = [
            min([q for q in all if q["depth"] == j and q["spec"] == k], key=lambda q: q["score"])
            for j, k in [(4, 4), (10, 10), (10, 3)]
        ]
        for k in C:
            tiles = []
            labels = []
            for mode in ("off", "on"):
                tiles.append(real(k, ON if mode == "on" else OFF))
                labels.append(mode)
                for r in winners:
                    tiles.append(img(dst / r["root"] / r[mode]["tag"] / (k + ".png")))
                    labels.append(r["name"])
            montage(tiles, labels, dst / (k + ".jpg"), 4, 220 if k in C[:2] else 294, 392)
    finally:
        ray.close()


if __name__ == "__main__":
    main()
