"""Audit the remaining ray budget against a preset in full-resolution, CUDA-return mode.

Use the same frozen sensor response and fixtures on the two calibration poses.
A switch between limit settings is followed by 12 extra draws. The last trial
repeats the first to measure order effects before trying anything held out.
"""

from sorbonne import Config, Env
from tools.surfaces import Regions, objective
from tools.fullspeed import estimate
from tools.masks import *
from time import perf_counter as clock
import os, json

D = RESULT / "speed" / "ray-budget"
PATHS = (
    (5, 3),
    (10, 10),
    (10, 3),
    (4, 3),
    (3, 3),
    (5, 2),
    (4, 2),
    (3, 2),
    (2, 2),
    (5, 1),
    (3, 1),
    (2, 1),
    (5, 3),
)


def measure(led):
    dst = D / ("on" if led else "off")
    dst.mkdir(parents=True, exist_ok=True)
    M = Regions("rtx-speed", led)
    shot = M.q
    cfg = Config(engine="isaac", quality="rtx-speed", chess=True, led=led)
    small = lambda im: cv.resize(im[:, :, :3], (320, 180), interpolation=cv.INTER_AREA).astype("f")
    rows = []
    with Env(cfg) as e:
        e.reset(options=shot["opts"])
        dev = e.renderer
        pose = last(fk(Q0 + np.array([0.055, 0.0, 0.0, 0.0, 0.0, 0.0]), 191))
        B = (
            pose,
            cameras(pose, {k: mat(q=R.from_rotvec([-0.051, 0.072, 0.0]).as_quat()) for k in C}),
            shot["specs"],
        )
        A = shot["links"], shot["cams"], shot["specs"]
        for j, (n, m) in enumerate(PATHS):
            tag = f"{n:02d}-{m:02d}-{j:02d}"
            dev.device.kit.call("gfx_bounces", n, m, True)
            for _ in range(12):
                dev.capture(*A)
            images = []
            costs = []
            for i, arg in enumerate([A] + [B] * 5 + [A] * 5 + [B, A] * 15 + [A] * 4):
                t = clock()
                _, image, timing = dev.capture(*arg)
                costs.append(
                    dict(total=(clock() - t) * 1e3, **{k: v * 1.0e3 for k, v in timing.items()})
                )
                if i < 11:
                    images.append({k: small(x) for k, x in image.items()})
            raw = dev.pinholes()
            score = M.score(raw, dst / tag)
            lag = {
                k: [estimate(None, [images[v][k] for v in ids]) for ids in ([0, 1, 5], [5, 6, 10])]
                for k in C
            }
            peak = max(obj["ratio"] for a in lag.values() for obj in a)
            t = {k: np.percentile([r[k] for r in costs], [50, 95, 100]).tolist() for k in costs[0]}
            row = dict(
                tag=tag,
                total=n,
                spec=m,
                lag=lag,
                peak=peak,
                regions=score,
                loss=objective(score),
                t=t,
                costs=costs,
            )
            rows.append(row)
            write(dst / "trials.json", plain(rows))
            print(
                tag,
                np.round(
                    [*t["total"][:2], row["loss"], peak]
                    + [
                        score["avg"][k] for k in ("board", "walls", "center", "render", "room", "robot")
                    ],
                    3,
                ),
            )


if __name__ == "__main__":
    measure(bool(int(sys.argv[1])))
