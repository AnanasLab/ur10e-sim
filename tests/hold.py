"""Slide a known PRE pair. Synthetic objects exercise two simultaneous contacts."""

from sorbonne import *
from sorbonne.model import *


def hold(e, shape, overlap, params=None):
    pre = 180
    links = last(fk(Q0, pre))
    A = links["left_inner_finger_pad"]
    B = links["right_inner_finger_pad"]
    center = 0.5 * (A[:3, 3] + B[:3, 3])
    width = gap(links) + overlap
    T = links["tool0"].copy()
    T[:3, 3] = center
    s = (
        block("check", pose=T, size=[width, 0.019, 0.03], mass=0.034)
        if shape == "box"
        else sphere("check", pose=T, radius=width / 2, mass=0.034)
    )
    o, i = e.reset(options={"pre": 174, "objects": [s]})
    if params:
        for g in ["left_inner_finger_pad", "right_inner_finger_pad"]:
            e.backend.m.geom_solref[e.backend.m.geom("arm_" + g).id] = params
    xyz = []
    forces = []
    count = 0
    log = []
    for j in range(480):
        o, r, done, trunc, i = e.step(dict(pre=min(pre, 174 + (j + 1) * 2)))
        q = i["objects"]["check"]["pose"]
        cs = i["contacts"]
        count += (
            len(
                {
                    name
                    for c in cs
                    for name in (c["a"], c["b"])
                    if "pad" in name and c["normal_N"] > 0.001
                }
            )
            == 2
        )
        forces.append(sum(c["normal_N"] for c in cs if "pad" in c["a"] or "pad" in c["b"]))
        xyz.append(q[:3, 3].tolist())
        if j in (0, 1, 2, 7, 30, 119, 239, 479):
            log.append([j + 1, len(cs), forces[-1], float((center - q[:3, 3])[2] * 1000)])
    return dict(
        shape=shape,
        overlap_mm=1000 * overlap,
        parameters=params,
        nominal_gap=gap(links),
        held_ticks=int(count),
        drop_mm=float(1000 * (center[2] - xyz[-1][2])),
        peak_pad_N=max(forces),
        events=i.get("physics_events"),
        callback_time=i.get("callback_time"),
        samples=log,
    )


if __name__ == "__main__":
    import sys

    for engine in sys.argv[1:] or ["mujoco", "isaac"]:
        sets = [None]
        out = []
        with Env(Config(engine=engine, hz=240)) as env:
            for shape in ("box", "sphere"):
                for overlap in [-0.001, 0.00025, 0.00075]:
                    for params in sets:
                        r = hold(env, shape, overlap, params)
                        print(
                            engine,
                            shape,
                            overlap,
                            params,
                            r["held_ticks"],
                            round(r["drop_mm"], 2),
                            round(r["peak_pad_N"], 2),
                            r.get("events"),
                            r.get("callback_time"),
                        )
                        if overlap > 0:
                            assert r["held_ticks"] >= 440 and abs(r["drop_mm"]) < 5, r
                        else:
                            assert r["held_ticks"] == 0 and r["drop_mm"] > 450, r
                        out.append(r)
        write(RESULT / f"hold-{engine}.json", out)
