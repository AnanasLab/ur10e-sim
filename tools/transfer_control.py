"""Paired states, manifolds and timings against the unbatched USD reader."""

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
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from time import perf_counter as clock
import gc

D = RESULT / "step-cost"
D.mkdir(exist_ok=True, parents=True)
loader = SourceFileLoader("sorbonne.unbatched", str(ROOT / "tools/controls/physx-v2.before"))
original = module_from_spec(spec_from_loader(loader.name, loader))
loader.exec_module(original)


def trajectory(group):
    if group == "chess":
        opts = read(RESULT / "cases/003656/case.json")["placement"]
        traj = read(RESULT / "motion/003656/sequence.json")["rows"]
        q, p = np.array([v["q"] for v in traj]), np.array([v["pre"] for v in traj])
        n = 16
    elif group == "spinning":
        p = np.arange(40, 221, 4)
        q = np.array([Q0] * len(p))
        opts = dict(
            objects=[
                dict(
                    name="chess" + str(j),
                    kind="piece",
                    symbol=c,
                    velocity=[0.04, 0.0, -0.1, 2.4, 4.0, 1.4],
                    pose=table_pose(-0.34 + 0.13 * j, 0.025, 0.04),
                )
                for j, c in enumerate("pRBqNk")
            ]
        )
        n = 1
    else:
        p = np.arange(120, 166, 3)
        q = np.array([Q0] * len(p))
        l = last(fk(Q0, p[0]))
        k = group + "_inner_finger_pad"
        a = l[k][:3, 3]
        b = l[("right" if group == "left" else "left") + "_inner_finger_pad"][:3, 3]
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
    cfg = Config(engine="isaac", quality="off", chess=group == "chess")
    first = objects(cfg, opts), last(fk(q[0], p[0]))
    u = np.arange(1, n + 1) / n
    values = [
        fk(q[j] + u[:, None] * (q[j + 1] - q[j]), p[j] + u * (p[j + 1] - p[j]))
        for j in range(len(p) - 1)
    ]
    return cfg, first, values, n


def run(which, group):
    cfg, first, values, n = trajectory(group)
    e = which(cfg)
    try:
        results = [e.reset(*first)]
        costs = []
        for frames in values:
            t = clock()
            state = e.advance(n, frames)
            costs.append((clock() - t) * 1e3)
            results.append(state)
        return results, costs
    finally:
        e.close()


def compare(group):
    out = dict(steps=0, contacts=0, pose=0.0, velocity=0.0, contact=0.0, separation=0.0, force=0.0)
    times = [[], []]
    for j in range(3):
        data = []
        for index in [0, 1] if j % 2 == 0 else [1, 0]:
            e = (original.Physics, Physics)[index]
            a, b = run(e, group)
            times[index] += b
            data.append(a)
            gc.collect()
        for u, v in zip(*data):
            out["steps"] += 1
            assert (
                u["physics_events"] == v["physics_events"]
                and u["solver_time"] == v["solver_time"]
                and u["callback_time"] == v["callback_time"]
            )
            for name in u["objects"]:
                for key in ("pose", "velocity"):
                    out[key] = max(
                        out[key],
                        float(np.max(np.abs(u["objects"][name][key] - v["objects"][name][key]))),
                    )
            assert len(u["contacts"]) == len(v["contacts"])
            for a, b in zip(u["contacts"], v["contacts"]):
                out["contacts"] += 1
                assert (a["a"], a["b"]) == (b["a"], b["b"])
                out["force"] = max(out["force"], abs(a["normal_N"] - b["normal_N"]))
                out["separation"] = max(out["separation"], abs(a["separation"] - b["separation"]))
                for key in ("pos", "normal"):
                    out["contact"] = max(out["contact"], float(np.max(abs(a[key] - b[key]))))
    out["median_p95_ms"] = [np.percentile(t, [50, 95]).tolist() for t in times]
    print("paired", group, out, flush=True)
    assert max(out[k] for k in ("pose", "velocity", "contact", "force", "separation")) < 1.0e-10
    return out


try:
    table = {}
    for group in ("chess", "spinning", "left", "right"):
        table[group] = compare(group)
        write(D / "transfer.json", table)
finally:
    app.close(wait_for_replicator=False)
