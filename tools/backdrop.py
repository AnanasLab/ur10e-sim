"""Control dark backdrops on a small field, before changing the room or the actual lights."""

from tools.score import *
from sorbonne.render import Ray
from sorbonne.light import light
from scipy.stats import qmc
import itertools


def configs():
    yield "untouched", None
    for use, scale in [(False, [1.0, 30.0, 380.0, 3500.0, 14500.0]), (True, [1.0, 0.51, 0.18, 1.5])]:
        for mask in (True, False):
            for gain in scale:
                yield (
                    ("diff" if use else "emit") + ("-mask" if mask else "") + "-" + str(gain),
                    dict(all=[gain, use, mask]),
                )


def eval_one(mode):
    base = RESULT / "fit" / "wall-rtx" / mode
    base.mkdir(exist_ok=True, parents=True)
    q = public(CASES["000622"])
    cfg = Config(engine="isaac", quality=mode, chess=True)
    r = Ray(cfg, cfg.quality, False)
    refs = {k: real(k) for k in C}
    masks = {k: load("000622", k)[0] for k in C}
    stats = []
    try:
        r.reset(q["specs"])
        old = r.capture(q["links"], q["cams"], q["specs"])[0]
        for tag, p in configs():
            t = time.perf_counter()
            out = old if p is None else r.kit.call("gfx_backdrop", p, 8)
            summary = {}
            for k, raw in out.items():
                w, h = RIG[k]["size"]
                if raw.shape[:2] != (h, w):
                    raw = cv.resize(raw, (w, h))
                x, lut, u = grade(k, raw, False)
                A = refs[k]
                g = masks[k]
                diff = cv.absdiff(A, x)

                def loss(m):
                    return float(np.mean(cv.mean(diff, m.astype("u1"))[:3]))

                if k == "right":
                    region = np.s_[5:109, 300:590]
                elif k == "left":
                    region = np.s_[275:450, 1:101]
                else:
                    region = np.s_[:16]
                summary[k] = dict(
                    bg=loss(g == 0),
                    fg=loss(g != 0),
                    stand=loss((g == 5) | (g == 6) | (g == 11)),
                    overall=float(np.mean(diff)),
                    obj=u["obj"],
                    actual=A[region].mean(),
                    value=x[region].mean(),
                    noise=luma(x[region]).std(),
                    raw=raw[region][:, :, :3].mean(),
                )
                put(base / tag / (k + ".jpg"), x, 96)
            score = float(
                np.mean([v["overall"] + 0.7 * v["fg"] + 0.26 * v["obj"] for k, v in summary.items()])
            )
            print(
                mode,
                tag,
                round(score, 2),
                np.round([summary[k]["raw"] for k in C[2:]] + [summary[k]["bg"] for k in C[2:]], 1),
                round(time.perf_counter() - t, 3),
            )
            stats.append(plain(dict(tag=tag, p=p, score=score, by=summary)))
            write(base / "data.json", stats)
    finally:
        r.close()
    best = sorted(stats, key=lambda q: q["score"])[:3]
    for k in C:
        names = ["reference", "untouched"] + [r["tag"] for r in best if r["tag"] != "untouched"]
        montage(
            [refs[k]] + [img(base / t / (k + ".jpg")) for t in names[1:]],
            names,
            base / (k + ".jpg"),
            len(names),
            243 if k in C[:2] else 308,
            410,
        )


if __name__ == "__main__":
    for m in sys.argv[1:] or ["rtx-live", "rtx-now"]:
        eval_one(m)
