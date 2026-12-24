"""Paired changes at constant exposure identify effects from the two panel interfaces."""

from tools.strip import *
from scipy.stats import qmc
import itertools
from tools.lighting import reflected_led
from tools.mirror_rays import *
from sorbonne.kit import Kit


def path(k, uv):
    v = np.vstack([g["vertices"] for g in STAND["Clear_span_robot"]])
    n = np.array(TABLE["Q"]) @ np.array([0.0, -np.sqrt(35) / 6, 1.0 / 6])
    d = (v @ n).max()
    a, b = ray(k, uv)
    w = a + b * ((d - a @ n) / (b @ n))[:, None]
    r = b - 2 * (b @ n)[:, None] * n
    return dict(
        pixels=uv,
        floor=a,
        glass=w,
        reflected=w + r * ((2.18 - w[:, 2]) / r[:, 2])[:, None],
        transmitted=a + b * ((2.18 - a[:, 2]) / b[:, 2])[:, None],
        occlusion=occlusions(k, [np.mean(uv, axis=0)]),
    )


def measure(k, a):
    x, y, u, v = ROIS[k]
    h = real(k)[y:v, x:u].min(2)
    s = a[y:v, x:u].min(2).astype(float)
    b = (h > 190).astype("u1")
    core = cv.erode(b, np.ones((4, 4), "u1")).astype(bool)
    near = cv.dilate(b, np.ones((14, 14), "u1")).astype(bool) & ~b.astype(bool)
    return dict(
        core=float(s[core].mean()),
        flank=float(s[near].mean()),
        contrast=float(s[core].mean() - s[near].mean()),
        p95=float(np.percentile(s, 95)),
        white_fraction=float((s[core] > 200).mean()),
        count=int(core.sum()),
    )


def report(kit, params, name, depth, layer, dst):
    root = dst / name
    if not (root / "core.json").exists():
        kit.call("gfx_bounces", depth, depth, True)
        kit.call("gfx_layer", *layer)
        raw = kit.call("gfx_configure", plain(params), False, 15)
        result = plain(dict(tag=name, depth=depth, layer=layer, params=params))
        for k, r in raw.items():
            a = lens(r, k)
            put(root / (k + "-raw.png"), r)
            result[k] = measure(k, a)
        write(root / "core.json", result)
    r = read(root / "core.json")
    print(
        name,
        [np.round([r[k]["core"], r[k]["contrast"], r[k]["white_fraction"]], 2).tolist() for k in C[2:]],
        flush=True,
    )
    return r


def variations(p):
    for depth in [10, 2, 3, 4, 6, 12]:
        yield "base" + str(depth), p, depth, (True, True)
    for i in [0, 4]:
        q = deepcopy(p)
        q["lights"][i][5] = 0.0
        yield f"no{i}", q, 10, (True, True)
        v = deepcopy(p)
        for j, L in enumerate(v["lights"]):
            if i != j:
                L[5] = 0.0
        yield f"only{i}", v, 10, (True, True)
        yield f"free{i}", v, 10, (False, False)
        yield f"cover{i}", v, 10, (True, False)
    yield "uncovered", p, 10, (False, True)
    yield "noBack", p, 10, (True, False)
    yield "none", p, 10, (False, False)
    for i, (r, t) in enumerate(itertools.product([0.03, 0.12, 0.27, 0.39], [False, True])):
        yield f"rough{i}", dict(p, frost=r, thin_frost=t), 10, (True, True)
    for j in range(5):
        q = deepcopy(p)
        q["lights"][4] = [-0.28, 0.83, 2.0, 0.585, 0.127, 40.0]
        q.update(
            frost=[0.02, 0.08, 0.17, 0.23, 0.31][j],
            wall_trans=0.84,
            clear_trans=0.94,
            glass=0.02,
            thin_frost=True,
        )
        yield f"chief{j}", q, 10, (True, True)


def run():
    dst = F / "interface"
    dst.mkdir(exist_ok=True)
    paths = {}
    for k in C[2:]:
        uv = outlines(k, ROIS[k])[0]
        paths[k] = path(k, uv)
        paths[k]["real"] = measure(k, real(k))
    write(dst / "traced.json", plain(paths))
    cfg = Config(engine="isaac", quality="rtx-single", chess=True, cameras=C[2:])
    links = last(fk(Q0, 0))
    cams = cameras(links)
    specs = objects(cfg, {})
    kit = Kit(cfg, render=True)
    try:
        kit.call("visual", specs, cfg.quality, False)
        kit.call("gfx_capture", links, cams, specs)
        tests = []
        for name, q, depth, layer in variations(light()):
            tests.append(report(kit, q, name, depth, layer, dst))
        write(dst / "stats.json", tests)
        for k in C[2:]:
            x, y, u, v = ROIS[k]
            tiles = [
                real(k)[y:v, x:u],
                *[lens(img(dst / t["tag"] / (k + "-raw.png")), k)[y:v, x:u] for t in tests],
            ]
            montage(tiles, ["photo", *[t["tag"] for t in tests]], dst / (k + ".jpg"), 6, v - y, u - x)
    finally:
        kit.close()


if __name__ == "__main__":
    run()
