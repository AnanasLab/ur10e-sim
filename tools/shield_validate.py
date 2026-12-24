"""Fresh renderer and cached material per option, optical controls on both captures."""

from tools.shield_search import *
from sorbonne.render import Ray
import os, subprocess, shutil

HOME = DEST / "aperture4"
paths = [(10, 10), (10, 3), (5, 5), (10, 4), (5, 3)]


def one(name):
    for led in (False, True):
        kind = "on" if led else "off"
        c = Config(engine="isaac", quality="rtx-now", chess=True, led=led)
        test = Regions(c.quality, led)
        q = test.q
        r = Ray(c, c.quality, led)
        try:
            r.reset(q["specs"])
            r.capture(q["links"], q["cams"], q["specs"])
            for total, spec in paths:
                seq = f"{total}-{spec}"
                r.kit.call("gfx_bounces", total, spec, True)
                # Full startup on the target profile. No switching textures in a worker.
                for _ in range(10):
                    r.capture(q["links"], q["cams"], q["specs"])
                frames = []
                times = []
                start = time.perf_counter()
                for i in range(8):
                    raw, t = r.capture(q["links"], q["cams"], q["specs"])
                    times.append((time.perf_counter() - start) * 1.0e3)
                    start = time.perf_counter()
                    if i in (0, 3, 7):
                        frames.append(raw)
                vals = []
                dst = HOME / seq / name / kind
                dst.mkdir(exist_ok=True, parents=True)
                for i, raw in enumerate(frames):
                    a = test.score(raw, dst if i == 2 else None)
                    vals.append(a)
                z = dict(
                    avg={k: float(np.mean([x["avg"][k] for x in vals])) for k in vals[0]["avg"]},
                    ms=times,
                    frames=vals,
                )
                z["score"] = objective(z)
                write(dst / "scores.json", plain(z))
                line("validate/" + name + "/" + kind + "/" + seq, z)
        finally:
            r.close()


def run():
    from tools.devices import execute

    folder = ROOT / "cache" / "verify-shaders"
    (folder / "artifacts").mkdir(exist_ok=True, parents=True)
    (folder / "logs").mkdir(exist_ok=True, parents=True)
    for k in ("sorbonne", "tools", "tests"):
        shutil.copytree(
            ROOT / k,
            folder / k,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for src in [ROOT / n for n in ("configs", "source", "results")] + [
        p for p in ART.iterdir() if p.name != "light.json"
    ]:
        link = folder / src.relative_to(ROOT)
        if not link.exists():
            link.symlink_to(src)
    recipes = read(D / "selection.json")
    top = [r for r in recipes if r["name"] != "current"][:2]
    items = dict(current=light())
    for z in top:
        items[z["name"]] = z["p"]
    opt = read(D / "train/ranking.json")
    for candidate in ("base61-99", "base80-99"):
        items[candidate] = next(r["p"] for r in opt if r["name"] == candidate)
    write(HOME / "inputs.json", items)
    for name, p in items.items():
        write(folder / "artifacts/light.json", p)
        if not (HOME / "5-3" / name / "on/scores.json").is_file():
            execute(folder, ["tools.shield_validate", name])
    report = []
    for name, p in items.items():
        values = {}
        for total, spec in paths:
            seq = f"{total}-{spec}"
            a, b = [read(HOME / seq / name / k / "scores.json") for k in ("off", "on")]
            vals = merge(a["avg"], b["avg"])
            values[seq] = dict(
                avg=vals, ms=np.median(a["ms"] + b["ms"]), value=objective(dict(avg=vals))
            )
            line(name + "/" + seq, values[seq])
        report.append(
            dict(name=name, p=p, summary=values, loss=np.mean([v["value"] for v in values.values()]))
        )
    report.sort(key=lambda t: t["loss"])
    write(HOME / "results.json", plain(report))
    for total, spec in paths:
        compare(HOME / f"{total}-{spec}", ["current", report[0]["name"]])
    print("chosen", report[0]["name"], report[0]["loss"])


if __name__ == "__main__":
    HOME.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1:
        one(sys.argv[1])
    else:
        run()
