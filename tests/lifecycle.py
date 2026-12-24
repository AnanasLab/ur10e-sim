"""Repeated Env, reset, change configuration, release and recreate in one Python process."""

from sorbonne import *
from sorbonne.model import *
from tests.benchmark import mem, plain
import numpy as np, sys, gc, ctypes
from time import perf_counter as clock
from collections import defaultdict


def current():
    egl = ctypes.CDLL("libEGL.so.1")
    egl.eglGetCurrentContext.restype = ctypes.c_void_p
    return bool(egl.eglGetCurrentContext())


def clean():
    gc.collect()
    before = mem()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    return dict(**mem(), before_trim_mib=before["rss_mib"], current=current())


def same(a, b):
    return float(np.mean(np.abs(a.astype("f") - b.astype("f"))))


def run(name, engine, modes, num):
    d = RESULT / "lifecycle"
    d.mkdir(exist_ok=True, parents=True)
    dst = d / (name + ".json")
    cfg = Config(engine=engine, robot=True, led=False, cameras=("wrist", "right"), objects=(block(),))
    res = dict(engine=engine, modes=modes, loops=num, start=clean(), passes=[])
    for j in range(num):
        with Env(cfg) as e:
            o, i = e.reset()
            assert not o["rgb"]
            obs = e.step()[0]
            s = e.state()
            rs = []
            for mode in modes:
                t = clock()
                e.configure_render(mode, led=False)
                a = e.render("wrist")["wrist"]
                assert e.time == 1 / 15 and len(e.render()) == 2
                a0 = a.copy()
                obs = e.step({"q": Q0 + [0.038, 0, 0, 0, 0, 0]})[0]
                b = obs["rgb"]["wrist"]
                assert np.array_equal(a, a0)
                c = e.restore(s)[0]["rgb"]["wrist"]
                assert e.time == 1 / 15 and same(a, c) < same(a, b) * 0.7 + 1.0
                ref = e.diagnostics()["objects"]["block"]["pose"].copy()
                e.configure_render("off")
                assert not e.render() and e.time == 1 / 15
                assert np.array_equal(ref, e.diagnostics()["objects"]["block"]["pose"])
                rs.append(
                    dict(
                        mode=mode,
                        difference=same(a, b),
                        restored=same(a, c),
                        elapsed=clock() - t,
                        after_off=clean(),
                    )
                )
                del a, b, c, a0
        e.close()
        z = clean()
        print(
            name,
            j,
            "rss",
            round(z["rss_mib"], 1),
            "gpu",
            z["gpu_used_mib"],
            "fds",
            z["main_fds"],
            "bound",
            z["current"],
            "children",
            z["children"],
            flush=True,
        )
        assert not z["children"]
        res["passes"].append(dict(modes=rs, after_close=z))
        write(dst, plain(res))
    for k in ("rss_mib", "gpu_used_mib", "main_fds"):
        x = [v["after_close"][k] for v in res["passes"]]
        res[k] = dict(delta=x[-1] - x[0], spread=max(x) - min(x), series=x)
    write(dst, plain(res))
    return res


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[4:], int(sys.argv[3]))
