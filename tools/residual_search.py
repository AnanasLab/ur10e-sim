"""Separate pre-baked architectural surfaces from point or triangle detail.
Tune exposure on paired apparatus-free regions with held-out image tiles."""

from tools.score import *
from sorbonne.gl import Raster
from sorbonne.native import Native, make
from sorbonne.light import light
from sorbonne.mjlight import parameters, apply
from scipy.stats import qmc
import itertools, sys

D = RESULT / "fit" / "residual"


def init(mode):
    train = {}
    for led, id in enumerate(["000622", "002259"]):
        q = public(CASES[id])
        for k in C:
            a = img(q["folder"] / (k + ".png"))
            m = load(id, k)[0]
            y, x = np.indices(m.shape)
            # Tile-based check for background colour calibration. Avoid edge pixels from the masks.
            visible = cv.erode((m == 0).astype("u1"), np.ones((7, 7), "u1")) != 0
            valid = (x // 70 + 2 * (y // 70)) % 4 == 0
            if visible.sum() < 500:
                continue
            train[led, k] = a, visible & ~valid, visible & valid
    return train


def quality(a, b, mask):
    if mask.sum() < 100:
        return None
    h = mask.astype("u1")
    abs_err = np.mean(cv.mean(cv.absdiff(a, b), h)[:3])
    x = luma(a)
    y = luma(b)

    def val(v):
        grad = cv.absdiff(v, cv.GaussianBlur(v, (5, 5), 0.98))
        return np.r_[cv.mean(v, h)[0], cv.meanStdDev(v, mask=h)[1].ravel(), cv.mean(grad, h)[0]]

    ga = val(x)
    gb = val(y)
    loss = np.abs(ga - gb)
    score = 0.74 * abs_err + 0.22 * loss[0] + 0.13 * loss[1] + 0.65 * loss[2]
    return dict(obj=score, mae=abs_err, ref=ga, sim=gb)


def trial(mode):
    train = init(mode)
    folder = D / mode
    folder.mkdir(parents=True, exist_ok=True)
    stats = []
    gl = mode != "mj"
    point = mode in ("studio", "sh3", "room")
    if mode == "studio":
        f = read(RESULT / "fit/ceiling/chosen.json")
    else:
        f = light("raster") if gl else parameters()
    base = [dict(trim=0.0, gain=1.0, channels=[1.0, 1.0, 1.0], emission=0.24)]
    rng = qmc.Halton(4, seed=1488)
    for t in [0.0, 0.026, 0.052, 0.082] if mode != "room" else [0.0]:
        for gain in [0.80, 1.0] if point and mode != "room" else [1.0]:
            for x in np.r_[np.array([[0.43, 0.77, 0.71, 0.42]]), rng.random(8 if point else 15)]:
                base.append(
                    dict(
                        trim=t,
                        gain=gain,
                        channels=[0.38 + 0.66 * x[0], 0.85 + 0.36 * x[1], 0.72 + 0.38 * x[2]],
                        emission=0.075 + 0.30 * x[3],
                    )
                )
    profiles = base
    out = []
    for led, id in enumerate(("000622", "002259")):
        cfg = Config(engine="mujoco", chess=True, quality=mode, led=bool(led))
        q = public(CASES[id])
        tfs = (q["links"], q["cams"], q["specs"])
        live = None
        r = None
        total = []
        try:
            for j, p in enumerate(profiles):
                args = p["trim"], p["gain"]
                if live != args:
                    if r is not None:
                        r.close()
                    if gl:
                        r = Raster(cfg, mode, bool(led))
                        r.room_override = p
                        r.reset(q["specs"])
                        r.lighting(f)
                    else:
                        r = Native(cfg, mode, bool(led))
                        r.load(make(cfg, q["specs"], params_mj=dict(f, roomProfile=p)))
                        ids = [(k, r.m.material(k).name) for k in range(r.m.nmat)]
                    live = args
                if gl:
                    r.program["roomGains"].value = tuple(p["channels"])
                else:
                    apply(r.m, dict(f, roomProfile=p), f["lights"], led, ids)
                current = r.capture(*tfs)[0]
                scores = {}
                frames = {}
                for k, raw in current.items():
                    x, _, _ = grade(k, raw, bool(led))
                    frames[k] = x
                    if (led, k) not in train:
                        continue
                    a, t, h = train[led, k]
                    scores[k] = dict(tune=quality(a, x, t), check=quality(a, x, h))

                def mean_s(section):
                    return np.mean(
                        [q[section]["obj"] for k, q in scores.items() if q[section] and k != "wrist"]
                    )

                trial = plain(
                    dict(
                        profile=p,
                        led=led,
                        index=j,
                        scores=scores,
                        obj=mean_s("tune"),
                        check=mean_s("check"),
                    )
                )
                total.append(trial)
                if j == 0 or trial["obj"] < min(r0["obj"] for r0 in total[:-1]) + 0.8:
                    for k, x in frames.items():
                        put(folder / str(led) / str(j) / (k + ".jpg"), x, 95)
            out.append(total)
            print(mode, led, "direct", total[0]["obj"], "top", min(r["obj"] for r in total), flush=True)
        finally:
            if r is not None:
                r.close()
    scored = []
    for i, p in enumerate(profiles):
        scores = [trial[i] for trial in out]
        scored.append(
            dict(
                profile=p,
                index=i,
                obj=float(np.mean([s["obj"] for s in scores])),
                check=float(np.mean([s["check"] for s in scores])),
                results=scores,
            )
        )
    scored.sort(key=lambda q: q["obj"])
    write(folder / "ranked.json", plain(scored))
    winner = scored[0]
    prior = next(s for s in scored if s["index"] == 0)
    print(mode, prior["check"], winner["check"], winner["profile"])
    for k in C[1:]:
        items = []
        labels = []
        for led in (0, 1):
            items.append(real(k, ON if led else OFF))
            labels.append("reference " + str(led))
            for ix in (0, winner["index"]):
                file = folder / str(led) / str(ix) / (k + ".jpg")
                if not file.exists():
                    continue
                items.append(img(file))
                labels.append(mode + " " + str(ix))
        if len(items) == 6:
            montage(items, labels, folder / (k + ".jpg"), 3, 266 if k == "shoulder_down" else 322, 430)


if __name__ == "__main__":
    for m in sys.argv[1:] or ["mj", "fast", "sh3", "room", "studio"]:
        trial(m)
