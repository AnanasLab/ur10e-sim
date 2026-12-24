"""Raw RTX training data. No held-out rows enter this program."""

import os, sys, cv2 as cv
from sorbonne import *
from sorbonne.model import *
from sorbonne.light import reference, light, deepcopy
from sorbonne.render import Ray


def settings(mode):
    p = reference()

    def v(k, x):
        return dict(p, **{k: x})

    if mode == "iso":
        for s in [100, 75, 50, 32, 24, 16, 12, 8, 4, 2, 1]:
            yield f"iso{s}", v("iso", s), False
        p["iso"] = 16
        for key, vals in [
            ("dome", [0.0, 3.0e4, 1.8e5]),
            ("rough", [0.1, 0.18, 0.35, 0.45, 0.6]),
            ("spec", [0.0, 0.8]),
            ("coat", [0.0, 0.6]),
        ]:
            for x in vals:
                yield f"{key}{x}", v(key, x), False
        for n in range(5):
            q = deepcopy(p)
            q["lights"][n][5] = 0.0
            yield f"lamp{n}off", q, False
        for j in [0, 1, 2, 3, 4, 5]:
            q = deepcopy(p)
            q["lights"][0][j] += [0.20, 0.20, 0.25, -0.25, -0.25, 36][j]
            yield f"key{j}", q, False
        for z in (2000.0, 10000.0, 30000.0, 100000.0, 300000.0, 1000000.0):
            yield f"led{z}", dict(p, ledEmission=z / 32, ledERP=z), True
    elif mode == "candidates":
        for tag, z in read(RESULT / "fit" / "candidates.json").items():
            yield tag, z["f"], z["led"]
    elif mode == "final":
        for on in (False, True):
            yield "on" if on else "off", light(), on
    else:
        raise ValueError(mode)


def run(mode):
    c = Config(engine="isaac", quality="rtx-single", chess=True)
    links = last(fk(Q0, 0))
    cams = cameras(links)
    specs = objects(c, {})
    ray = Ray(c, c.quality, False)
    try:
        ray.reset(specs)
        ray.capture(links, cams, specs)
        base = RESULT / "fit" / mode
        base.mkdir(parents=True, exist_ok=True)
        for tag, p, led in settings(mode):
            d = base / tag
            d.mkdir(exist_ok=True)
            data = {"light": p, "led": led}
            if (d / "params.json").exists() and read(d / "params.json") == data:
                continue
            raw = ray.kit.call("gfx_configure", p, led, 6)
            for k, a in raw.items():
                assert cv.imwrite(str(d / f"{k}.png"), a[:, :, ::-1])
            write(d / "params.json", data)
            print(
                tag,
                [
                    (k, round(float(a.mean()), 1), round(float((a > 250).mean()), 3))
                    for k, a in raw.items()
                ],
            )
    finally:
        ray.close()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "iso")
