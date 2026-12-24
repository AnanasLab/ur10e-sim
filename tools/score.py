"""Compute individual and aggregate metrics without a learned scoring network or alignment."""

from tools.percept import *
from tests.benchmark import BENCH
from tests.paired import PAIRS
from collections import defaultdict
import csv, time, sys, os

QUAL = RESULT / "quality"
MODES = (*RASTER_MODES, *NATIVE_MODES, *RAY_MODES, *CYCLES_MODES)
ENGINES = ("mujoco", "isaac")
ORIG = {
    "Four": (ATLAS / "outputs/Four", "-sim.png"),
    "LightFit": (ATLAS / "outputs/LightFit", ".png"),
    "full": (SRC / "control/s1-full-p1", ".png"),
    "no-splat": (SRC / "control/s0-full-p1", ".png"),
    "raster": (SRC / "control/s1-raster-p1", ".png"),
}
CASES = {s[0]: s for s in shots()}
ADDED = RESULT / "transfer"
MORE = read(ADDED / "series.json") if (ADDED / "series.json").exists() else []
for clip in MORE:
    CASES.update({s[0]: s for s in shots(clip) if s[0].startswith("move-")})


def modes():
    for m in MODES:
        for engine in ENGINES:
            if engine == "isaac" and m in NATIVE_MODES:
                continue
            yield engine, m


def seq(id):
    return "motion" if id.startswith("move-") else "static"


def path(engine, mode, id):
    if seq(id) == "motion":
        clip = id.split("-")[1]
        if clip in MORE:
            return ADDED / clip / engine / mode / (id[-2:] + ".npz")
        return BENCH / engine / mode / "motion" / (id[-2:] + ".npz")
    return PAIRS / engine / mode / id / "01.npz"


def ready(engine, mode, id):
    if not path(engine, mode, id).exists():
        return False
    if seq(id) == "motion":
        if id.split("-")[1] in MORE:
            return (path(engine, mode, id).parent / "verified.json").exists()
        return (BENCH / engine / mode / "metrics.json").exists()
    return (PAIRS / engine / mode / id / "state.json").exists()


def sample(engine, mode, id):
    if engine == "control":
        assert id == "000622"
        parent, suffix = ORIG[mode]
        return {k: img(parent / (k + suffix)) for k in C}
    with np.load(path(engine, mode, id)) as f:
        return {k: f[k] for k in f.files}


PHASE = RESULT / "side-phase" / "003656"


def adjusted(id):
    return PHASE.parent / id.split("-")[1] / "alternative" / id.rsplit("-", 1)[-1]


def stats_file(engine, mode, id):
    return QUAL / engine / mode / (id + ".json")


def render_mean(rows):
    by = defaultdict(list)
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (float, int)) and not isinstance(v, bool) and np.isfinite(v):
                by[k].append(v)
    return dict(n=len(rows), **{k: float(np.mean(z)) for k, z in by.items()})


def domain(id):
    if seq(id) == "motion" and id.split("-")[1] in MORE:
        return "motion-" + id.split("-")[1]
    if id in ["212636", "221651"]:
        return "shift-off"
    if id in ["004215", "004215b"]:
        return "extra-on"
    if id in ["191536", "234932"]:
        return "clutter-off"
    if id in ["000622", "002259"]:
        return "fit-off" if id == "000622" else "fit-on"
    return "motion" if seq(id) == "motion" else "held-on"


def one(engine, mode, id, force=False):
    f = stats_file(engine, mode, id)
    if (
        f.exists()
        and not force
        and (engine == "control" or f.stat().st_mtime > path(engine, mode, id).stat().st_mtime)
    ):
        return
    f.parent.mkdir(exist_ok=True, parents=True)
    s = CASES[id]
    q = public(s)
    record = sample(engine, mode, id)
    allrows = {}
    alt = {}
    for k in C:
        a = img(q["folder"] / (k + ".png"))
        b = record[k]
        if "pose_" + k in record:
            assert np.max(abs(record["pose_" + k] - q["cams"][k])) < 2e-6, (engine, mode, id, k)
        allrows[k] = photometry(k, q, a, b, record.get("raw_" + k))
        if seq(id) == "motion" and k in ("left", "right") and (adjusted(id) / (k + ".png")).is_file():
            alt[k] = photometry(k, q, img(adjusted(id) / (k + ".png")), b, record.get("raw_" + k))
    av = render_mean(allrows.values())
    write(
        f,
        dict(
            engine=engine,
            mode=mode,
            id=id,
            led=q["led"],
            series=domain(id),
            cameras=allrows,
            average=av,
            alternative=alt,
        ),
    )
    print(
        engine,
        mode,
        id,
        *(
            round(av[n], 3)
            for n in ("mae", "fg_mae", "board_mae", "piece_edge", "cell_de76", "rim_error")
        ),
        flush=True,
    )


def compare(a, b, id, force=False):
    s = QUAL / "cross" / ("_".join((*a, *b))) / (id + ".json")
    if (
        s.exists()
        and not force
        and s.stat().st_mtime > max(path(*x, id).stat().st_mtime for x in (a, b))
    ):
        return
    s.parent.mkdir(exist_ok=True, parents=True)
    x, y = [sample(*v, id) for v in (a, b)]
    out = {}
    for k in C:
        m, idx = load(id, k)
        e = cv.absdiff(x[k], y[k])
        out[k] = dict(
            mae=mean(e),
            mae_chess=mean(cv.mean(e, mask=np.uint8((m >= 1) & (m <= 4)))[:3]),
            mae_stand=mean(cv.mean(e, mask=np.uint8(m != 0))[:3]),
            p99=float(np.percentile(e[::4, ::4], 99.0)),
            max=float(e.max()),
            raw_mae=mean(cv.absdiff(x["raw_" + k], y["raw_" + k])),
        )
    positions = 1000 * np.linalg.norm(x["objects"][:, 3:12:4] - y["objects"][:, 3:12:4], axis=1)
    write(
        s,
        dict(
            id=id,
            a=a,
            b=b,
            series=domain(id),
            cameras=out,
            average=render_mean(out.values()),
            position_mm_max=float(positions.max()),
        ),
    )


def tabfile(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    keys = list(dict.fromkeys(k for r in rows for k in r if not isinstance(r[k], (dict, list))))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 8) if type(v) == float else v for k, v in r.items()})


def aggregate():
    allrows = []
    bys = {}
    between = []
    for engine, mode in [*modes(), *(("control", m) for m in ORIG)]:
        frames = {}
        for id in CASES:
            f = stats_file(engine, mode, id)
            if not f.exists():
                continue
            r = read(f)
            for k, row in r["cameras"].items():
                allrows.append(
                    dict(
                        engine=engine,
                        mode=mode,
                        id=id,
                        camera=k,
                        series=domain(id),
                        led=r["led"],
                        **row,
                    )
                )
    for f in (QUAL / "cross").glob("*/*.json"):
        rec = read(f)
        for k, v in rec["cameras"].items():
            between.append(
                dict(
                    engine_mode_a="/".join(rec["a"]),
                    engine_mode_b="/".join(rec["b"]),
                    id=rec["id"],
                    series=rec["series"],
                    camera=k,
                    **v,
                    position_mm_max=rec["position_mm_max"],
                )
            )

    def group(rows, keys):
        bunch = defaultdict(list)
        for r in rows:
            bunch[tuple(r[k] for k in keys)].append(r)
        return [dict(zip(keys, j), **render_mean(batch)) for j, batch in bunch.items()]

    grouped = group(allrows, ["engine", "mode", "series"])
    tabfile(QUAL / "per-frame.csv", allrows)
    tabfile(QUAL / "per-camera.csv", group(allrows, ["engine", "mode", "series", "camera"]))
    tabfile(QUAL / "summary.csv", grouped)
    tabfile(QUAL / "cross.csv", between)
    tabfile(QUAL / "cross-summary.csv", group(between, ["engine_mode_a", "engine_mode_b", "series"]))
    write(QUAL / "summary.json", grouped)
    print("rows", len(allrows), "pairs", len(between), "groups", len(grouped))


def score(args):
    what = args[0] if args else "all"
    force = "--force" in args
    if what in ("control", "all"):
        for m in ORIG:
            one("control", m, "000622", force)
    if what not in ("control", "summary"):
        for id in CASES:
            if what in ("motion", "static") and seq(id) != what:
                continue
            for engine, m in modes():
                if what == "one" and (engine != args[1] or m != args[2]):
                    continue
                if what == "cross":
                    continue
                if ready(engine, m, id):
                    one(engine, m, id, force)
            if what in ("cross", "all"):
                for x, y in [
                    *((("mujoco", m), ("isaac", m)) for m in MODES if m not in NATIVE_MODES),
                    (("mujoco", "mj"), ("isaac", "rtx")),
                    (("mujoco", "mj-low"), ("isaac", "rtx-low")),
                ]:
                    if all(path(*z, id).exists() and stats_file(*z, id).exists() for z in (x, y)):
                        compare(x, y, id, force)
    if what != "one":
        aggregate()


if __name__ == "__main__":
    score(sys.argv[1:])
