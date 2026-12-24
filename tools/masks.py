"""Independent per-pixel evaluation masks. Use nominal placements for both solvers."""

from tools.grade import *
from tools.scenarios import case, ALL, SETS
from sorbonne.visual import records
from sorbonne.cycles import plain
from functools import lru_cache
import sys, ctypes as ct, os

MASKS = RESULT / "masks"


def shots(clip="003656"):
    for idx in ALL:
        p = case(idx)
        yield idx, SETS / idx, p["placement"], p["split"], p["led"]
    d = RESULT / "motion" / clip
    p = case(clip)
    for row in read(d / "sequence.json")["rows"]:
        key = "%02d" % row["i"]
        yield (
            "move-" + clip + "-" + key,
            d / "real" / key,
            dict(p["placement"], q=row["q"], pre=row["pre"]),
            "motion",
            p["led"],
        )


def public(shot):
    key, folder, opts, split, led = shot
    links = last(fk(opts.get("q", Q0), opts.get("pre", 0)))
    cams = cameras(links)
    specs = objects(Config(chess=True), opts)
    return dict(
        id=key,
        folder=folder,
        opts=opts,
        split=split,
        led=led,
        links=links,
        cams=cams,
        specs=specs,
        B=asmat(opts.get("board", SCENE["board"])),
    )


@lru_cache(None)
def raster():
    lib = ct.CDLL(str(ART / "zbuffer.so")).drawMesh
    lib.argtypes = [ct.c_int, ct.c_int, ct.c_double, ct.c_int, ct.c_int] + [ct.c_void_p] * 5
    lib.restype = None
    return lib


CLASSES = [
    "room",
    "board",
    "white",
    "black",
    "clock",
    "table",
    "wall",
    "frame",
    "robot",
    "pad",
    "led",
    "clear",
]


def label(r, indices):
    m = r["material"]
    key = r["owner"]
    if key in indices:
        return indices[key]
    if key in ("clock", "board"):
        return CLASSES.index(key)
    if m == "RobotiqPads":
        return 9
    if key:
        return 8
    if m == "Acrylic_base":
        return 5
    if m in ("Acrylic_guards", "Frosted_PMMA___long_backing"):
        return 6
    if m == "Clear_PMMA___inner_sheet":
        return 11
    if m == "strip":
        return 10
    if m.startswith("Baked_") or m in ("Carpet", "Archive_Ceiling_diffusers"):
        return 0
    return 7


def mask(q, rs, k):
    w, h = RIG[k]["size"]
    n = RIG[k]["near"]
    K = np.ascontiguousarray(RIG[k]["K"], float)
    z = np.zeros((h, w), "f")
    tags = np.zeros((h, w), "u2")
    proj = np.linalg.inv(q["cams"][k])
    tfs = {"": I, **q["links"], **{nm: o["pose"] for nm, o in q["specs"].items()}}
    indices = {nm: idx for idx, (nm, o) in enumerate(q["specs"].items(), 100) if o["kind"] == "piece"}
    # Adjudicate the overlay after testing visibility of its frosted backing.
    sheets = []
    for r in rs:
        tag = label(r, indices)
        t = np.ascontiguousarray(proj @ tfs[r["owner"]], float)
        a = np.ascontiguousarray(r["data"], "f")
        assert a.shape == (len(a), 8) and len(a) % 3 == 0
        if tag == 11:
            sheets.append((a, t))
            continue
        raster()(
            w,
            h,
            n,
            tag,
            len(a),
            a.ctypes.data,
            t.ctypes.data,
            K.ctypes.data,
            tags.ctypes.data,
            z.ctypes.data,
        )
    back = tags == 6
    for a, t in sheets:
        raster()(
            w,
            h,
            n,
            11,
            len(a),
            a.ctypes.data,
            t.ctypes.data,
            K.ctypes.data,
            tags.ctypes.data,
            z.ctypes.data,
        )
    tags[(tags == 11) & back] = 6
    xy = warp(k).xy
    if xy.size:
        tags = cv.remap(tags, xy, None, cv.INTER_NEAREST)
    labels = tags.astype("u1")
    for nm, num in indices.items():
        labels[tags == num] = 2 if q["specs"][nm]["symbol"].isupper() else 3
    return labels, tags, indices


def save(q, force=False):
    d = MASKS / q["id"]
    if (d / "geom.json").exists() and not force:
        return
    d.mkdir(exist_ok=True, parents=True)
    rs = list(records(Config(chess=True), q["specs"]))
    summary = {}
    lut = np.uint8(
        [
            [52, 56, 66],
            [210, 174, 121],
            [244, 243, 235],
            [43, 36, 30],
            [160, 52, 49],
            [89, 124, 145],
            [101, 153, 167],
            [154, 150, 129],
            [87, 185, 232],
            [230, 79, 61],
            [245, 227, 144],
            [178, 199, 219],
        ]
    )
    for k in C:
        a, t, nm = mask(q, rs, k)
        assert cv.imwrite(
            str(d / (k + ".png")), np.stack((a, np.minimum(255, t).astype("u1"), np.zeros_like(a)), 2)
        )
        ref = img(q["folder"] / (k + ".png"))
        assert ref.shape[:2] == a.shape
        data = lut[a]
        put(d / (k + ".jpg"), cv.addWeighted(ref, 0.6, data, 0.4, 0.0), 92)
        summary[k] = {name: int((a == j).sum()) for j, name in enumerate(CLASSES)}
        y, x = np.nonzero(a == 1)
        if not len(x):
            print("no board", q["id"], k)
    write(d / "geom.json", plain(dict(cameras=q["cams"], counts=summary, ids=nm, board=q["B"])))
    print(
        q["id"],
        "board",
        *[s["board"] for s in summary.values()],
        "pad",
        *[s["pad"] for s in summary.values()],
        flush=True,
    )


def load(key, k):
    a = cv.imread(str(MASKS / key / (k + ".png")))
    if a is None:
        raise FileNotFoundError(key)
    return a[..., 0], a[..., 1]


if __name__ == "__main__":
    for s in shots():
        save(public(s), "--force" in sys.argv)
