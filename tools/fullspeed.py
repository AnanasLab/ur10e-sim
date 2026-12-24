"""Timed full sensor captures while alternating between two actual poses. No task clock."""

from tools.masks import *
from sorbonne.render import Ray
from sorbonne.model import *
from time import perf_counter as clock


def recipes():
    for indirect in [True, False]:
        for total, spec in [(10, 10), (10, 4), (10, 2), (8, 8), (6, 6), (5, 5), (4, 4), (3, 3), (2, 2)]:
            yield dict(bounces=total, spec=spec, indirect=indirect)


def estimate(start, series):
    a = series[0]
    b = series[-1]
    mask = np.max(abs(a - b), axis=2) > 45
    if not mask.any():
        return dict(count=0, separation=0.0, ratio=100.0, spread=float(np.std(a)))
    base = np.mean(abs(a[mask] - b[mask]))
    e = np.mean(abs(series[1][mask] - b[mask]))
    return dict(
        count=int(mask.sum()),
        separation=float(base),
        ratio=float(e / max(0.1, base)),
        spread=float(np.std(a)),
    )


def run(name, led):
    dst = RESULT / "speed" / name / ("on" if led else "off")
    dst.mkdir(parents=True, exist_ok=True)
    tag = "002259" if led else "000622"
    shot = public(next(s for s in shots() if s[0] == tag))
    cfg = Config(engine="isaac", quality="rtx-now", chess=True, led=led)
    r = Ray(cfg, cfg.quality, led)
    specs = shot["specs"]
    test = last(fk(Q0 + np.array([0.055, 0.0, 0.0, 0.0, 0.0, 0.0]), 191))
    B = (
        test,
        cameras(test, {k: mat(q=R.from_rotvec([-0.051, 0.072, 0.0]).as_quat()) for k in C}),
        specs,
    )
    A = shot["links"], shot["cams"], specs
    rows = []

    def tiny(x):
        return cv.resize(x[:, :, :3], (320, 180), interpolation=cv.INTER_AREA).astype("f")

    try:
        r.reset(specs)
        print(r.kit.log)
        r.capture(*A)
        for j, var in enumerate(recipes()):
            id = "trial%02d" % j
            costs = []
            variant = dict(var, led=led)
            stat, image = r.kit.call("gfx_room_test", None, variant, 7)
            frames = []
            y = None
            for i, arg in enumerate([A, B, B, B, B, A, B, A, B, A, B, A, B, A, B, A, A, A, A]):
                t = clock()
                data, timing = r.capture(*arg)
                costs.append(
                    dict(total=(clock() - t) * 1e3, **{k: v * 1.0e3 for k, v in timing.items()})
                )
                frames.append({k: tiny(x) for k, x in data.items()})
                if i == 0:
                    y = data
            q = {}
            for k in C:
                ref = img(shot["folder"] / (k + ".png"))
                raw = y[k][:, :, :3].copy()
                put(dst / id / (k + "-raw.png"), raw)
                score = estimate(None, [f[k] for f in frames[:5]])
                alt = estimate(None, [frames[i][k] for i in [4, 5, 18]])
                if score["spread"] < 2.0:
                    q[k] = score
                    continue
                x, _, u = grade(k, raw, led)
                put(dst / id / (k + ".png"), x)
                score.update(
                    mae=mae(x, ref),
                    curve=u["obj"],
                    color=u["DE"],
                    reverse=alt["ratio"],
                    contrast=float(x.std()),
                )
                q[k] = score
            res = dict(id=id, parameters=var, ms=costs, A=stat, details=q)
            for k in ("total", "render", "read", "update"):
                res[k] = np.percentile([v[k] for v in costs[1:]], [50, 95]).tolist()
            for k in ("mae", "curve", "contrast", "color"):
                res[k] = float(np.mean([v.get(k, 999.0) for v in q.values()]))
            res["lag"] = float(
                max(max(v.get("ratio", 100.0), v.get("reverse", 100.0)) for v in q.values())
            )
            rows.append(res)
            print(
                id,
                var,
                np.round(res["total"], 2),
                np.round([res[x] for x in ("mae", "curve", "contrast", "color", "lag")], 3),
                flush=True,
            )
            write(dst / "trials.json", plain(rows))
    finally:
        r.close()


if __name__ == "__main__":
    for led in (True, False):
        run(sys.argv[1] if len(sys.argv) > 1 else "baseline", led)
