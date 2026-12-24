"""Motion must change physical contacts in addition to camera matrices."""

from sorbonne import *
from sorbonne.model import *
import sys


def probe(engine, which="left"):
    names = ["left_inner_finger_pad", "right_inner_finger_pad"]
    k = names[int(which == "right")]
    other = names[1 - names.index(k)]
    pre = 120
    l = last(fk(Q0, pre))
    A = l[k]
    B = l[other]
    axis = (B[:3, 3] - A[:3, 3]) / np.linalg.norm(A[:3, 3] - B[:3, 3])
    pos = A[:3, 3] + axis * (0.00375 + 0.005 + 0.0015)
    spec = dict(
        name="probe",
        kind="sphere",
        size=0.005,
        mass=0.003,
        velocity=np.r_[np.zeros(3), [0.25, -0.4, 0.15]],
        pos=pos,
    )
    with Env(Config(engine=engine, objects=(spec,), hz=240)) as env:

        def execute(move):
            o, i = env.reset(options=dict(pre=pre))
            rows = []
            for j in range(1, 16):
                o, r, t, l, i = env.step(dict(pre=pre + (3 * j if move else 0)))
                a = i["objects"]["probe"]
                cs = [c for c in i["contacts"] if "probe" in (c["a"], c["b"])]
                dp = a["pose"][:3, 3] - pos
                dz = np.array([0, 0, -9.81 * j * (j + 1) / (2 * 240**2)])
                rows.append(
                    dict(
                        step=j,
                        time=o["time_s"],
                        gap=o["gap_m"],
                        displacement_mm=float((dp - dz) @ axis * 1000),
                        pose=a["pose"].tolist(),
                        velocity=a["velocity"].tolist(),
                        contacts=[
                            dict(
                                pair=[c["a"], c["b"]],
                                depth=c["separation"],
                                normal=c["normal"].tolist(),
                                force=c["normal_N"],
                            )
                            for c in cs
                        ],
                    )
                )
            return rows

        r = {"hold": execute(False), "sweep": execute(True), "repeat": execute(True)}
    write(RESULT / f"contact-{engine}-{which}.json", r)
    for tag in r:
        z = r[tag]
        print(
            engine,
            which,
            tag,
            np.round([c["displacement_mm"] for c in z], 3),
            [
                (c["step"], c["contacts"][0]["pair"], round(c["contacts"][0]["force"], 4))
                for c in z
                if c["contacts"]
            ][:3],
        )
    assert max(abs(c["displacement_mm"]) for c in r["hold"]) < 0.01 and not any(
        c["contacts"] for c in r["hold"]
    )
    assert (
        any(k in x["pair"] for c in r["sweep"] for x in c["contacts"])
        and 9 < r["sweep"][-1]["displacement_mm"] < 16
    )
    assert (
        max(abs(a["displacement_mm"] - b["displacement_mm"]) for a, b in zip(r["sweep"], r["repeat"]))
        < 0.01
    )
    return r


if __name__ == "__main__":
    for e in sys.argv[1:] or ["mujoco", "isaac"]:
        for k in ["left", "right"]:
            probe(e, k)
