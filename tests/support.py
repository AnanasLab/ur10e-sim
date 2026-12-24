"""Static height map and a control rigid box. Probe without the robot and without chess."""

from sorbonne import *
from sorbonne.paths import RESULT, write
from sorbonne.cycles import plain
from time import perf_counter as clock
import numpy as np, sys


def array(e, plinth, shape="box"):
    level = 0.115 if plinth else 0.0
    spec = []
    if plinth:
        spec.append(
            block("reference", pose=table_pose(z=level - 0.0035), fixed=True, size=(1.19, 0.47, 0.007))
        )
    positions = {}
    for x in [-0.535, -0.267, 0.0, 0.267, 0.535]:
        for y in [-0.159, 0.0, 0.159]:
            name = "object" + str(len(positions))
            positions[name] = [x, y]
            p = table_pose(x, y, level + 0.0151)
            spec.append(
                sphere(name, radius=0.015, pose=p)
                if shape == "sphere"
                else block(name, pose=p, size=[0.043, 0.056, 0.03])
            )
    o, i = e.reset(options={"objects": spec})
    base = table_pose(0, 0, level)
    z = base[:3, 2]

    def heights(s):
        pose = s["pose"]
        R = pose[:3, :3]
        space = z @ (pose[:3, 3] - base[:3, 3])
        dz = space - (abs(z @ R) @ np.array([0.0215, 0.028, 0.015]) if shape == "box" else 0.015)
        return [1000 * (space - 0.015), dz * 1000]

    all_h = []
    raw = []
    for j in range(120):
        o, _, _, _, i = e.step()
        all_h.append([heights(i["objects"][k]) for k in positions])
        sel = "reference" if plinth else "working_surface"
        raw.append([c["separation"] * 1e3 for c in i["contacts"] if sel in (c["a"], c["b"])])
    h = np.array(all_h)
    a = h[-10:].mean(0)
    print(
        e.cfg.engine,
        "reference" if plinth else "table",
        shape,
        "mm",
        a.mean(0).round(5),
        "range",
        a.min(0).round(4),
        a.max(0).round(4),
        "separations",
        np.mean(raw[-1]),
        flush=True,
    )
    return dict(
        shape=shape,
        ref=plinth,
        n=len(spec) - int(plinth),
        positions=positions,
        height_mm=a.tolist(),
        worst=float(np.max(abs(a[:, 1]))),
        contact_mean_mm=np.mean(raw[-1]),
        contacts=len(raw[-1]),
        early=h[:6].mean(1).tolist(),
    )


def run(engine, tag="final"):
    with Env(Config(engine=engine, robot=False, cameras=(), hz=240)) as env:
        checks = [array(env, p, shape) for shape in ("box", "sphere") for p in (False, True)]
    write(RESULT / ("support-" + engine + "-" + tag + ".json"), plain(checks))
    return checks


if __name__ == "__main__":
    run(*sys.argv[1:])
