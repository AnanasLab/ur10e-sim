"""Study the path between the prescribed poses, USD changes and PhysX kinematics."""

from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "multi_gpu": False,
        "disable_viewport_updates": True,
        "enable_crashreporter": False,
    }
)
from sorbonne.physx import *
from pxr import Sdf
from time import perf_counter as clock
from contextlib import nullcontext
import traceback

D = RESULT / "step-cost"
D.mkdir(exist_ok=True, parents=True)


def chunks(e, frames, mode):
    # Sdf.ChangeBlock requires keeping derived scenegraph queries outside the block.
    mat = xf
    root = e.stage.GetRootLayer()
    sd = [(root.GetAttributeAtPath(a.GetAttr().GetPath()), frames[k]) for k, a in e.kine.items()]
    at = [(a, frames[k]) for k, a in e.kine.items()]
    if mode == "presampled":
        convert = lambda x: Gf.Matrix4d(*x)
        sd = [
            (a, np.array(poses.transpose(0, 2, 1), order="C").reshape(len(poses), 16).tolist())
            for a, poses in sd
        ]
        mat = convert
    x = np.zeros(6)
    for i in range(len(next(iter(frames.values())))):
        t = clock()
        if mode == "old":
            for attr, poses in at:
                attr.Set(xf(poses[i]))
        elif mode == "change":
            with Sdf.ChangeBlock():
                for attr, poses in at:
                    attr.Set(xf(poses[i]))
        elif mode != "hold":
            with Sdf.ChangeBlock():
                for attr, poses in sd:
                    attr.default = mat(poses[i])
        u = clock()
        e.sim.simulate(e.dt, e.tick * e.dt)
        v = clock()
        e.sim.fetch_results()
        w = clock()
        e.tick += 1
        e.elapsed += e.dt
        x[:3] += (u - t, v - u, w - v)
    t = clock()
    e.api.update_transformations(False, True, True, False)
    u = clock()
    state = e.state()
    v = clock()
    x[3:5] = u - t, v - u
    return state, x


def trial(which, mode):
    e = Physics(Config(engine="isaac", chess=which == "chess", quality="off"))
    try:
        if which == "chess":
            opts = read(RESULT / "cases/003656/case.json")["placement"]
            traj = read(RESULT / "motion/003656/sequence.json")["rows"]
            q, p = np.array([v["q"] for v in traj]), np.array([v["pre"] for v in traj])
            n = 16
        else:
            p = np.arange(120, 166, 3)
            q = np.array([Q0] * len(p))
            l = last(fk(Q0, p[0]))
            k = "left_inner_finger_pad" if which == "left" else "right_inner_finger_pad"
            a = l[k][:3, 3]
            b = l[("right" if which == "left" else "left") + "_inner_finger_pad"][:3, 3]
            pos = a + (b - a) / np.linalg.norm(b - a) * 0.01025
            opts = dict(
                objects=[
                    dict(
                        name="probe",
                        kind="sphere",
                        size=0.005,
                        mass=0.003,
                        velocity=np.r_[np.zeros(3), [0.25, -0.4, 0.15]],
                        pos=pos,
                    )
                ]
            )
            n = 1
        e.reset(objects(e.cfg, opts), last(fk(q[0], p[0])))
        if mode == "old" and which == "chess":
            print(
                "pose functions",
                [
                    (
                        str(type(api)),
                        [
                            n
                            for n in dir(api)
                            if any(
                                t in n.lower()
                                for t in (
                                    "target",
                                    "kinematic",
                                    "transform",
                                    "pose",
                                    "attach",
                                    "update",
                                    "rigid_body",
                                )
                            )
                        ],
                    )
                    for api in (e.api, e.sim)
                ],
            )
        u = np.arange(1, n + 1) / n
        costs = []
        states = []
        counts = []
        forces = []
        for j in range(len(p) - 1):
            t = clock()
            frames = fk(q[j] + u[:, None] * (q[j + 1] - q[j]), p[j] + u * (p[j + 1] - p[j]))
            t1 = clock()
            state, stamp = chunks(e, frames, mode)
            stamp[-1] = clock() - t
            costs.append([*stamp, t1 - t])
            states.append(
                np.concatenate(
                    [np.r_[v["pose"].ravel(), v["velocity"]] for v in state["objects"].values()]
                )
            )
            counts.append(len(state["contacts"]))
            forces.append(sum(v["normal_N"] for v in state["contacts"]))
        assert e.events == e.tick
        return np.array(costs) * 1000, np.array(states), counts, forces
    finally:
        e.close()


def main():
    report = {}
    for which in ["chess", "left", "right"]:
        cases = report[which] = {}
        for mode in ["old", "change", "sdf", "presampled", "hold"]:
            try:
                stamps = []
                drifts = []
                for repeat in range(3 if which == "chess" else 1):
                    cost, a, b, c = trial(which, mode)
                    if mode == "old":
                        x, y, z = a, b, c
                    stamps.extend(cost)
                    drifts.append(
                        [
                            float(np.max(np.abs(a - x))),
                            bool(b == y),
                            float(np.max(np.abs(np.array(c) - z))),
                        ]
                    )
                v = cases[mode] = dict(
                    costs=np.round(np.percentile(stamps, [50, 95], axis=0), 4).tolist(), drifts=drifts
                )
                print("bench", which, mode, v["costs"][0], drifts[-1], flush=True)
                write(D / "usd.json", report)
            except Exception:
                traceback.print_exc()


try:
    main()
finally:
    app.close(wait_for_replicator=False)
