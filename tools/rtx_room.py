"""Separate path budget, diffuse/irradiant material controls and splat duplications."""

from tools.residual_search import *
from sorbonne.render import Ray
from tools.studio_fit import Fit, TRAIN
from tools import studio_fit as base

P = F / "rtx-room"


def recipes(low):
    # Compare changing the field to changing only the exposure, in both light states.
    prev = "unset"

    def row(variant, n, g, f, tag):
        nonlocal prev
        if g == "same":
            w = {}
        else:
            w = dict(walls={"all": [g, True, True], "Floor": [f, True, True]})
        setting = dict(bounces=n, **w)
        change = prev != variant
        prev = variant
        return tag, variant, setting, change

    start = 4 if low else 10
    yield row(None, start, "same", None, "previous")
    for n in [4, 5, 6, 8, 10] if low else [10]:
        for g, f in [(0.51, 0.125), (0.75, 0.064), (0.65, 0.226)]:
            yield row(None, n, g, f, f"original-{n}-{g}")
    for j, (gain, trim, degree) in enumerate(
        [
            (0.9, 0.026, 3),
            (0.8, 0.082, 3),
            (1.0, 0.082, 3),
            (0.68, 0.082, 3),
            (0.86, 0.114, 3),
            (0.9, 0.082, 0),
        ]
    ):
        v = dict(gain=gain, trim=trim, degree=degree)
        for n in [4, 6] if low else [10]:
            for g, f in [(0.51, 0.125), (0.75, 0.064), (0.65, 0.226), (0.36, 0.085), (0.91, 0.18)]:
                yield row(v, n, g, f, f"{j}-{n}-{g}")


def evaluate(mode):
    p = P / mode
    p.mkdir(exist_ok=True, parents=True)
    low = mode == "rtx-live"
    base.D = p / "sweep"
    s = Fit.__new__(Fit)
    s.q = {g: public(CASES[g]) for g in TRAIN}
    s.refs = {(k, g): img(s.q[g]["folder"] / (k + ".png")) for g in TRAIN for k in C}
    s.masks = {(k, g): load(g, k)[0] for g in TRAIN for k in C}
    train = init(mode)

    def loss(x, ref, m, k, g):
        t = train.get((TRAIN.index(g), k))
        z = dict(tune=0.0, check=0.0, bg_mae=0.0, bg_mean=0.0, bg_sd=0.0)
        if t:
            _, v, h = t
            a = quality(x, ref, v)
            b = quality(x, ref, h)
            if a and b:
                z.update(
                    tune=a["obj"],
                    check=b["obj"],
                    bg_mae=a["mae"],
                    bg_mean=a["ref"][0],
                    bg_sd=a["ref"][1],
                )
        return z

    s.material_test = loss
    cfg = Config(engine="isaac", quality=mode, chess=True)
    scores = []
    for led in (False, True):
        q = s.q[TRAIN[led]]
        r = Ray(cfg, cfg.quality, led)
        trial = []
        try:
            r.reset(q["specs"])
            r.capture(q["links"], q["cams"], q["specs"])
            for tag, v, settings, change in recipes(low):
                t0 = time.perf_counter()
                t, raw = r.kit.call(
                    "gfx_room_test", v if change else None, dict(settings, led=led), 10 if change else 6
                )
                a = s.measure(raw, tag, dict(settings, field=v), led, False)
                pick = lambda b: 0.5 * sum(a["scores"][k][b] for k in C[2:])
                a.update(
                    background=pick("tune"),
                    validation=pick("check"),
                    elapsed=time.perf_counter() - t0,
                    t_ms=t,
                )
                a["score"] = a["obj"] + 0.255 * pick("tune")
                trial.append(a)
                print(
                    "case",
                    tag,
                    led,
                    np.round([a["score"], a["obj"], pick("tune"), pick("check"), np.median(t)], 2),
                    flush=True,
                )
                write(p / ("on.json" if led else "off.json"), plain(trial))
                for k, frame in raw.items():
                    x, _, _ = grade(k, frame, led)
                    put(p / ("on" if led else "off") / tag / (k + ".jpg"), x, 96)
            scores.append(trial)
        finally:
            r.close()
    joint = []
    for a, b in zip(*scores):
        assert a["tag"] == b["tag"]
        joint.append(
            dict(
                tag=a["tag"],
                p=a["p"],
                obj=(a["score"] + b["score"]) / 2,
                app_ms=float(np.median(a["t_ms"] + b["t_ms"])),
                fg=(a["obj"] + b["obj"]) / 2,
                bg=(a["background"] + b["background"]) / 2,
                validation=(a["validation"] + b["validation"]) / 2,
            )
        )
    joint.sort(key=lambda q: q["obj"])
    write(p / "joint.json", joint)
    names = ["previous", joint[0]["tag"]]
    if low:
        for n in [4, 6, 10]:
            name = next(r["tag"] for r in joint if r["p"]["bounces"] == n)
            if name not in names:
                names.append(name)
    else:
        names.extend(
            [next(t["tag"] for t in joint if t["tag"].startswith(pre)) for pre in ("original", "1-")]
        )
    for k in C:
        tiles = []
        labels = []
        for g, on in zip(TRAIN, ("off", "on")):
            tiles.extend([s.refs[k, g]] + [img(p / on / n / (k + ".jpg")) for n in names])
            labels.extend([on] + names)
        montage(tiles, labels, p / (k + ".jpg"), 1 + len(names), 215 if k in C[:2] else 285, 380)


if __name__ == "__main__":
    for m in sys.argv[1:] or ["rtx-live", "rtx-now"]:
        evaluate(m)
