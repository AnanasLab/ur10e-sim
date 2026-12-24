"""CPU encodes for the private gallery. Originals are retained on the server."""

from tools.score import *
from PIL import Image, features
from pathlib import Path
import cv2 as cv
from concurrent.futures import ProcessPoolExecutor
import csv, sys, os

PUB = ROOT / "viewer/public"
IM = PUB / "im"
FOLD = RESULT / "folded"


def stem(id, slug, k):
    return IM / id / (slug + "_" + k)


def variants(base, a, raw, small, ts):
    def web(path, v, quality=95, method=2):
        file = Path(str(base) + path + ".webp")
        if file.exists() and file.stat().st_mtime > ts:
            return
        file.parent.mkdir(exist_ok=True, parents=True)
        dst = file.with_suffix(".%s.part" % os.getpid())
        Image.fromarray(v).save(dst, format="WEBP", method=method, quality=quality, exact=True)
        dst.replace(file)

    web("", a)
    if raw is not None:
        web("_raw", raw)
    if small:
        w = min(a.shape[1], 512)
        tiny = cv.resize(a, (w, round(a.shape[0] * w / a.shape[1])), interpolation=cv.INTER_AREA)
        web("_s", tiny, 78, 2)


def done(base, ts, raw=True, small=False):
    for suffix in [""] + (["_raw"] if raw else []) + (["_s"] if small else []):
        f = Path(str(base) + suffix + ".webp")
        if not f.exists() or f.stat().st_mtime < ts:
            return False
    return True


def fold_task(i):
    import tools.folded as f

    id = "fold-%03d" % i
    v = stem(id, "real", f.K)
    if not done(v, 0, False, True):
        variants(v, f.photo(i), None, True, 0)
    for m in read(FOLD / "metric.json")["modes"]:
        base = stem(id, m, f.K)
        lut = FOLD / (m + "-response.json")
        ts = max(lut.stat().st_mtime, f.rawpath(m, i).stat().st_mtime)
        if done(base, ts, True, True):
            continue
        raw = img(f.rawpath(m, i))
        v = f.optical(m, i)
        obs = cv.LUT(v, np.asarray(read(lut), "u1")[None])
        variants(base, obs, raw, True, ts)
    return id


def scene_task(x):
    engine, name = x
    ts = (RESULT / "exports" / engine / name / "verified.json").stat().st_mtime
    for k in C:
        v = stem("native-" + name, engine, k)
        if not done(v, ts, False):
            variants(v, img(RESULT / "exports" / engine / name / (k + ".png")), None, False, ts)
    return x


def frame_task(x):
    engine, mode, id = x
    moving = seq(id) == "motion"
    if engine == "ref":
        s = CASES[id]
        for k in C:
            f = s[1] / (k + ".png")
            ts = f.stat().st_mtime
            v = stem(id, "real", k)
            if not done(v, ts, False, moving):
                variants(v, img(f), None, moving, ts)
            if moving and k in ("left", "right") and (adjusted(id) / (k + ".png")).is_file():
                g = adjusted(id) / (k + ".png")
                when = g.stat().st_mtime
                key = stem(id, "shifted", k)
                if not done(key, when, False, True):
                    variants(key, img(g), None, True, when)
        return x
    slug = engine + "-" + mode
    ts = 0 if engine == "control" else path(engine, mode, id).stat().st_mtime
    if all(done(stem(id, slug, k), ts, engine != "control", moving) for k in C):
        return x
    rec = sample(engine, mode, id)
    for k in C:
        variants(stem(id, slug, k), rec[k], rec.get("raw_" + k), moving, ts)
    return x


def run(which="all", workers=2):
    assert features.check("webp")
    with ProcessPoolExecutor(max_workers=workers) as pool:

        def jobs(f, parts):
            start = time.perf_counter()
            for n, x in enumerate(pool.map(f, parts)):
                if n % 20 == 0:
                    print(f.__name__, n, x, round(time.perf_counter() - start, 1), flush=True)

        if which in ("all", "ref"):
            jobs(
                frame_task, [("ref", "", id) for id in CASES] + [("control", m, "000622") for m in ORIG]
            )
        if which in ("all", "native"):
            jobs(
                scene_task,
                [
                    (engine, name)
                    for engine in ENGINES
                    for name in ("empty", "stand", "drop", "chess", "chess_led")
                    if (RESULT / "exports" / engine / name / "verified.json").exists()
                ],
            )
        if which in ("all", "static", "motion", "frames"):
            jobs(
                frame_task,
                [
                    (engine, m, id)
                    for engine, m in modes()
                    for id in CASES
                    if (which in ("all", "frames") or seq(id) == which) and ready(engine, m, id)
                ],
            )
        if which == "folded" or (which == "all" and (FOLD / "metric.json").is_file()):
            jobs(fold_task, range(246))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "all", int(sys.argv[2]) if len(sys.argv) > 2 else 2)
