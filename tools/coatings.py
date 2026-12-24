"""Radiometric alternatives for the acrylic interfaces, same mechanical assembly in every trial."""

from tools.tune import *
import tools.tune as driver
from sorbonne.light import light

dest = F / "coatings"
driver.root = dest
PANEL = dict(
    wrist=[(54, 4, 177, 35), (300, 4, 406, 34), (68, 232, 140, 258), (297, 237, 390, 263)],
    shoulder_down=[(55, 114, 186, 157), (251, 120, 389, 163)],
    left=[(159, 79, 244, 96), (310, 162, 326, 191)],
    right=[(218, 80, 303, 99), (146, 121, 160, 146)],
)
STRIP = dict(
    wrist=[(46, 102, 77, 143), (391, 89, 423, 134)],
    shoulder_down=[(38, 187, 78, 214), (381, 206, 415, 243)],
    left=[(330, 226, 418, 290), (150, 119, 178, 165)],
    right=[(70, 254, 105, 298), (228, 158, 275, 204)],
)


def features(a, k):
    return [patches(a, k, r) for r in (PANEL, STRIP, WALL)]


def panel_score(a, b, k):
    A = features(a, k)
    B = features(b, k)
    return dict(
        panels=mae(A[0], B[0]),
        std=float(abs(A[0].std(axis=0) - B[0].std(axis=0)).mean()),
        panels_rgb=A[0].mean(axis=0).tolist(),
        reference_rgb=B[0].mean(axis=0).tolist(),
        rect=mae(A[1], B[1]),
        wall=mae(A[2], B[2]),
    )


def measure(r):
    led = r["params"]["led"]
    panels = {
        k: panel_score(img(dest / r["tag"] / (k + "-graded.png")), real(k, ON if led else OFF), k)
        for k in C
    }
    score = sum(0.25 * e["panels"] + 0.11 * e["std"] + 0.18 * e["rect"] for e in panels.values()) / len(
        panels
    )
    vals = dict(tag=r["tag"], total=r["obj"] + score, old=r["obj"], details=panels)
    print("panel", r["tag"], round(score, 2), round(r["obj"] + score, 2))
    return vals


def choices():
    p = read(F / "rtx_fit.json")
    yield "baseline", p
    p = deepcopy(p)
    p["lights"][4] = [-0.29, 0.984, 2.18, 0.62, 0.165, 23.5]
    yield "moved", p
    for i, (clear, frost, w) in enumerate(
        itertools.product([False, True], [False, True], [0.08, 0.32, 0.6, 0.87])
    ):
        yield "trans-" + str(i), dict(p, thin_clear=clear, thin_frost=frost, wall_trans=w)
    for i, point in enumerate(qmc.Halton(11, seed=39188).random(64)):
        p1 = deepcopy(p)
        x = point.tolist()
        p1.update(
            thin_clear=x[0] > 0.5,
            thin_frost=x[1] > 0.5,
            wall_trans=0.06 + 0.84 * x[2],
            guard_trans=0.23 + 0.68 * x[3],
            frost=0.30 + 0.51 * x[4],
            glass=0.02 + 0.1 * x[5],
            clear_trans=0.8 + 0.20 * x[6],
            short_rough=0.28 + 0.38 * x[7],
        )
        p1["wall"] = (np.array([0.42, 0.51, 0.61]) * (0.55 + 1.01 * x[8])).tolist()
        p1["short"] = (np.array([0.415, 0.48, 0.55]) * (0.61 + 0.84 * x[9])).tolist()
        p1["lights"][4][5] = 10.0 + 38 * x[10]
        yield f"fit-{i:02d}", p1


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
        for tag, p in choices():
            results.append(measure(optimise(ray, tag, p, False, 6)))
        ranking = sorted(results, key=lambda x: x["total"])
        write(dest / "ranked.json", ranking)
        best = []
        for i, r in enumerate(ranking[:4] + [results[0]]):
            p = read(dest / r["tag"] / "score.json")["params"]["light"]
            vals = [
                measure(optimise(ray, f"check-{i}-{int(led)}", p, led, 15)) for led in (False, True)
            ]
            best.append(
                dict(
                    candidate=r["tag"],
                    params=p,
                    repeated=vals,
                    value=0.6 * vals[0]["total"] + 0.4 * vals[1]["total"],
                )
            )
        best.sort(key=lambda x: x["value"])
        write(dest / "candidates.json", best)
        for k in C:
            labels = []
            tiles = []
            for led in (False, True):
                labels.append("camera")
                tiles.append(real(k, ON if led else OFF))
                for v in [best[0], next(r for r in best if r["candidate"] == "baseline")]:
                    tag = v["repeated"][int(led)]["tag"]
                    labels.append(v["candidate"])
                    tiles.append(img(dest / tag / (k + "-graded.png")))
            montage(tiles, labels, dest / (k + ".jpg"), 3, 240 if k in C[:2] else 320, 426)
        print([(v["candidate"], round(v["value"], 3)) for v in best])
    finally:
        ray.close()


if __name__ == "__main__":
    run()
