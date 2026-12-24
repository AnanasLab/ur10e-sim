"""Constrain the fifth panel with mirror rays. Avoid the occluding back wall."""

from tools.coatings import *
import tools.coatings as coatings
from tools.lighting import reflected_led

dest = F / "floorlamp"
driver.root = dest
coatings.dest = dest
ROIS = dict(left=(460, 330, 590, 475), right=(35, 400, 165, 480))


def residual(a, b, k):
    x, y, u, v = ROIS[k]

    def f(z):
        p = z[y:v, x:u].min(2)
        w = np.clip((p.astype(float) - 180.0) / 50, 0.0, 1.0)
        Y, X = np.mgrid[y:v, x:u]
        return w, [
            float((w * X).sum() / max(w.sum(), 0.1)),
            float((w * Y).sum() / max(w.sum(), 0.1)),
            float(w.sum()),
        ]

    p, c = f(a)
    q, d = f(b)
    score = float(np.sum(np.abs(p - q)) / max(50.0, np.sum(q)))
    return dict(observed=d, predicted=c, relative_area_error=score)


def variants():
    p = read(F / "coatings/candidates.json")[0]["params"]
    yield "moved", p
    for i, (x, y, z, dx, dy, pw) in enumerate(
        [
            (-0.48, 0.067, 2.18, 0.52, 0.09, 18),
            (-0.29, 0.83, 2.18, 0.62, 0.165, 23),
            (-0.205, 0.83, 1.94, 0.571, 0.135, 22),
            (-0.24, 0.877, 2.05, 0.60, 0.136, 24),
            (-0.18, 0.77, 1.85, 0.56, 0.15, 18),
        ]
    ):
        r = deepcopy(p)
        r["lights"][4] = [x, y, z, dx, dy, pw]
        yield "prior-" + str(i), r
    for i, y in enumerate(qmc.Halton(6, seed=280).random(40)):
        q = deepcopy(p)
        L = (
            np.array([-0.31, 0.70, 1.79, 0.415, 0.088, 12.0])
            + np.array([0.205, 0.158, 0.39, 0.272, 0.108, 32.0]) * y
        )
        L[1] = min(L[1], 0.94 - 0.5 * L[4])
        q["lights"][4] = L.tolist()
        yield f"fit-{i:02d}", q


def score(r):
    led = r["params"]["led"]
    panels = measure(r)
    reflects = {
        k: residual(img(dest / r["tag"] / (k + "-graded.png")), real(k, ON if led else OFF), k)
        for k in ROIS
    }
    return dict(
        tag=r["tag"],
        total=panels["total"] + 3.45 * sum(v["relative_area_error"] for v in reflects.values()),
        panels=panels,
        reflections=reflects,
        params=r["params"]["light"],
    )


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
            results.append(score(optimise(ray, tag, p, False, 6)))
        ranking = sorted(results, key=lambda x: x["total"])
        write(dest / "ranked.json", ranking)
        best = []
        for i, v in enumerate(ranking[:4] + [results[0], results[1]]):
            a = score(optimise(ray, f"check-{i}", v["params"], False, 16))
            a["seed"] = v["tag"]
            best.append(a)
        best.sort(key=lambda x: x["total"])
        write(dest / "candidates.json", best)
        for k in ROIS:
            labels = []
            tiles = []
            for tag in ["photo", best[0]["tag"], "check-4", "check-5"]:
                labels.append(tag)
                tiles.append(real(k) if tag == "photo" else img(dest / tag / (k + "-graded.png")))
            montage(tiles, labels, dest / (k + ".jpg"), 2, 360, 480)
        print([(v["seed"], round(v["total"], 3)) for v in best])
        print(best[0]["reflections"])
    finally:
        ray.close()


if __name__ == "__main__":
    run()
