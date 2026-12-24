"""Isolate diffuser radiance from area-light power and camera response."""

from tools.floorlamp import residual, ROIS
from tools.coatings import panel_score
from tools.grade import *
from sorbonne.light import light
from sorbonne.render import Ray
from sorbonne.cycles import plain
from copy import deepcopy
from pathlib import Path
import sys


def profile(a, k):
    if k == "wrist":
        z = a[176:250, 465:565].min(2).T
        x = np.arange(z.shape[1]) + 176.0
    else:
        if k not in ["left", "right"]:
            return {}
        v = np.arange(3, 49)
        r = 275.0 - v * 0.337 if k == "right" else 95.0 + v * 0.218
        x = np.arange(-21, 22)
        z = a[v[:, None] * 2, np.round(r[:, None] * (640 / 360) + x).astype(int)].min(2)
    peak = np.max(z, 1)
    floor = np.percentile(z, 25, axis=1)
    w = np.clip(z - floor[:, None] - 19.0, 0.0, 255.0)
    avg = (w * x).sum(1) / w.sum(1).clip(0.01)
    return dict(
        peak=float(peak.mean()),
        spread=float((peak - floor).mean()),
        coverage=float((peak >= 235).mean()),
        area=float(np.mean((z > 200).sum(1))),
        center=float(np.median(avg[peak - floor > 26.0])) if (peak - floor > 26).any() else 0.0,
    )


def difference(src, goal):
    return sum(
        abs(src[k] - goal[k]) * w
        for k, w in dict(peak=0.043, spread=0.024, coverage=2.0, area=0.28, center=0.13).items()
    )


def score(k, raw, led):
    target = real(k, ON if led else OFF)
    b, lut, s = grade(k, raw, led)
    prof = profile(b, k)
    aim = profile(target, k)
    pan = panel_score(b, target, k)
    glint = residual(b, target, k) if k in ROIS else None
    d = difference(prof, aim) if prof and led else 0.0
    result = dict(
        k=k,
        obj=s["obj"],
        full=mae(b, target),
        profile=prof,
        real=aim,
        strip_loss=d,
        glint=glint,
        panel=pan,
    )
    result["total"] = (
        result["obj"]
        + 0.19 * result["full"]
        + 0.24 * pan["panels"]
        + 0.10 * pan["rect"]
        + d
        + (2.6 * glint["relative_area_error"] if glint else 0.0)
    )
    return result, b


def trial(ray, p, led, tag, dst, n=8):
    out = dst / tag
    if (out / "stats.json").exists():
        r = read(out / "stats.json")
        if r["p"] == plain(p) and r["n"] == n:
            return r
    raw = ray.kit.call("gfx_configure", plain(p), led, n)
    scores = {}
    for k, a in raw.items():
        stats, b = score(k, a, led)
        scores[k] = stats
        put(out / (k + ".png"), b)
        put(out / (k + "-raw.png"), a)
    res = plain(
        dict(
            tag=tag,
            n=n,
            led=led,
            p=p,
            scores=scores,
            total=float(np.mean([v["total"] for v in scores.values()])),
        )
    )
    write(out / "stats.json", res)
    print(
        tag,
        np.round([res["total"], *[v["obj"] for v in scores.values()]], 2),
        [
            np.round([s["profile"][name] for name in ["peak", "area", "spread"]], 2).tolist()
            for s in scores.values()
            if s["profile"]
        ],
        flush=True,
    )
    return res


def visual(d, rows, k):
    def patch(a):
        if k == "left":
            return a[:158, 112:249]
        if k == "right":
            return a[:158, 391:528]
        if k == "shoulder_down":
            return np.hstack([a[100:576, 20:202], a[100:576, 1695:1920]])
        return a[102:255, 278:570]

    photos = [patch(real(k, s)) for s in [OFF, ON]]
    photos += [patch(img(d / r["tag"] / (k + ".png"))) for r in rows]
    montage(
        photos,
        ["off", "on", *[r["tag"] for r in rows]],
        d / (k + ".jpg"),
        6 if k != "wrist" else 4,
        185,
        162 if k != "wrist" else 353,
    )


def sweep():
    path = F / "strip"
    path.mkdir(exist_ok=True)
    cfg = Config(engine="isaac", quality="rtx-single", chess=True)
    links = last(fk(Q0, 0))
    cams = cameras(links)
    specs = objects(cfg, {})
    ray = Ray(cfg, cfg.quality, False)
    try:
        ray.reset(specs)
        ray.capture(links, cams, specs)
        p = light()
        off = trial(ray, p, False, "off", path, 12)
        tests = []
        for e in [0.0, 32.0, 320.0, 3200.0, 12000.0, 64000.0, 190000.0, 6.0e5, 1.3e6]:
            tests.append(trial(ray, dict(p, ledEmission=e), True, "e" + str(int(e)), path, 11))
        for k in C:
            visual(path, [off, *tests], k)
        write(path / "ranked.json", sorted(tests, key=lambda r: r["total"]))
    finally:
        ray.close()


if __name__ == "__main__":
    sweep()
