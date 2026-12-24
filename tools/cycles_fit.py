"""Calibrate area-light distribution and response without re-reading held-out scenes."""

from tools.grade import *
from tools.coatings import panel_score
from sorbonne.cycles import Cycles, plain
from sorbonne.light import reference, light
from sorbonne.visual import room_meshes
from scipy.stats import qmc
from copy import deepcopy
import sys, time


def ledpeak(a):
    s = a[174:252, 465:565].mean(2)
    return float((s.max(0) - np.percentile(s, 25, axis=0)).mean()), float((s > 200).sum(0).mean())


def objective(a, b, k, led):
    g = eval_fit(k, b, led)
    p = panel_score(b, a, k)
    k1 = mae(a, b)
    total = g["obj"] + 0.2 * p["panels"] + 0.09 * p["std"] + 0.08 * p["rect"] + 0.10 * k1
    if led and k == "wrist":
        obs, sw = ledpeak(a)
        pred, tw = ledpeak(b)
        g.update(strip=[pred, tw])
        total += 0.031 * abs(obs - pred) + 0.36 * abs(tw - sw)
    return dict(total=total, full=k1, **g, panel=p)


def trial(d, p, led, tag, dst, links, cams, specs):
    t = time.perf_counter()
    d.call("configure", plain(p), led)
    small, times = d.capture(links, cams, specs)
    scores = {}
    path = dst / tag
    for k, raw in small.items():
        w, h = RIG[k]["size"]
        raw = cv.resize(raw, (w, h))
        b, lut, stats = grade(k, raw, led)
        a = real(k, ON if led else OFF)
        scores[k] = objective(a, b, k, led)
        scores[k].update(
            raw=float(raw.mean()), p99=float(np.percentile(raw, 99)), coverage=float((raw > 252).mean())
        )
        put(path / (k + "-raw.png"), raw)
        put(path / (k + ".png"), b)
    score = float(
        np.average(
            [v["total"] for v in scores.values()],
            weights=[
                {"wrist": 0.4, "shoulder_down": 0.28, "left": 0.16, "right": 0.16}[k] for k in scores
            ],
        )
    )
    r = plain(dict(tag=tag, led=led, score=score, diagnostics=scores, params=p, times=times))
    write(path / "data.json", r)
    print(
        tag,
        round(score, 2),
        np.round(
            [
                [v[j] for j in ("obj", "full", "cells", "floor", "wall", "raw", "p99", "coverage")]
                for v in scores.values()
            ],
            2,
        ).tolist(),
        round(time.perf_counter() - t, 2),
        flush=True,
    )
    return r


def small(src, base):
    out = deepcopy(src)
    if base:
        for i, L in enumerate(out["lights"]):
            L[-1] *= [0.285, 0.20, 0.205, 0.26, 0.112][i]
    return out


def control():
    q = reference()
    p = small(light(), True)
    base = dict(q, ledPoints=p["ledPoints"])
    yield "orig", base, False
    yield "common", p, False
    yield "on", dict(base, blenderLED=4.0), True
    yield "on2", dict(p, blenderLED=12.0, blenderEmission=16.0), True


def run():
    dst = F / "cycles-a"
    dst.mkdir(exist_ok=True)
    c = Config(quality="cycles-preview", chess=True, cameras=C)
    d = Cycles(c, c.quality, False)
    links = last(fk(Q0, 0))
    cams = cameras(links)
    specs = objects(c, {})
    try:
        d.reset(specs)
        out = []
        for tag, p, led in control():
            out.append(trial(d, p, led, tag, dst, links, cams, specs))
        d.call("surround", [(v["path"], v["tex"], v["data"].tobytes()) for v in room_meshes()])
        out.append(trial(d, reference(), False, "room", dst, links, cams, specs))
        for k in C:
            names = ["real", "orig", "common", "room", "lit", "on", "on2"]
            pages = [
                real(k),
                *[img(dst / tag / (k + ".png")) for tag in names[1:4]],
                real(k, ON),
                *[img(dst / tag / (k + ".png")) for tag in names[5:]],
            ]
            montage(pages, names, dst / (k + ".jpg"), 4, 238 if k in C[:2] else 318, 424)
        write(dst / "trials.json", out)
    finally:
        d.close()


if __name__ == "__main__":
    run()
