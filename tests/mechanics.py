"""Physical and API controls with no renderer. No solver internals."""

from sorbonne import *
from sorbonne.paths import RESULT, write
from tests.contract import raises, near
import numpy as np
from time import perf_counter as clock
from copy import deepcopy
import sys


def slide(e, name, speed):
    t = table_pose(0.25, 0, 0.01005)
    v = t[:3, 0] * speed
    obj = block(name, pose=t, size=[0.062, 0.048, 0.020], velocity=[*v, 0.0, 0.0, 0.0])
    opt = dict(objects=[obj])
    o, i = e.reset(options=opt)
    pose = i["objects"][name]["pose"]
    near(pose, t)
    assert i["contact_sample"] == (
        "current_pose" if e.cfg.engine == "mujoco" else "unavailable_at_reset"
    )
    rows = []
    normals = []
    counts = []
    N = []
    for j in range(120):
        o, _, _, _, i = e.step()
        assert i["contact_ticks"] == ((j + 1, j + 1) if e.cfg.engine == "mujoco" else (j, j + 1))
        s = i["objects"][name]
        pos = t[:3, :3].T @ (s["pose"][:3, 3] - t[:3, 3])
        vel = t[:3, :3].T @ s["velocity"][:3]
        rows.append(np.r_[pos, vel])
        counts.append(len(i["contacts"]))
        N.append(sum(c["normal_N"] for c in i["contacts"]))
        for c in i["contacts"]:
            assert {c["a"], c["b"]} == {name, "working_surface"}
            normals.append(c["normal"] @ t[:3, 2] * (1 if c["b"] == name else -1))
    v = np.array(rows)
    assert min(normals) > 0.985 and min(counts[-20:]) >= 1
    assert max(np.linalg.norm(v[-20:, 3:], axis=-1)) < 0.003
    return v, dict(
        name=name,
        speed=speed,
        dx_mm=float(v[-1, 0] * 1000),
        dy_mm=float(v[-1, 1] * 1000),
        dz_mm=float(v[-1, 2] * 1000),
        weight=float(np.mean(N[-25:])),
        expected=float(0.065 * 9.81 * t[2, 2]),
        min_normal_cos=float(min(normals)),
        steady_contacts=float(np.mean(counts[-20:])),
    )


def mechanics(engine):
    runs = []
    tests = []
    with Env(Config(engine=engine, robot=False, cameras=(), hz=240)) as env:
        for i, v in enumerate([0.22, 0.44, 0.68, -0.44, -0.68]):
            x, r = slide(env, "object", v)
            y, s = slide(env, "pad_1", v)
            delta = np.max(abs(x - y))
            runs.append(x)
            tests.append(dict(r, delta_name=float(delta)))
            print(
                engine,
                v,
                "shift",
                np.round([r["dx_mm"], r["dy_mm"], r["dz_mm"]], 3),
                "name delta",
                delta,
                flush=True,
            )
            assert delta < 1e-6 and abs(r["weight"] - r["expected"]) < 0.08
            assert np.sign(r["dx_mm"]) == np.sign(v)
        for obj in [
            block(fixed="false"),
            block("world"),
            {"kind": "box"},
            block("board"),
            block(velocity=[1, 2]),
            {"name": "bad", "kind": "piece", "symbol": "z"},
        ]:
            raises(lambda: env.reset(options={"objects": [obj]}))
        for bad in [2.4, -3, True]:
            raises(lambda: env.reset(seed=bad))
        env.reset(seed=2)
        for key, val in [
            ("tick", 3),
            ("commands", [[0, 1]]),
            ("objects", {}),
            ("initial", {"other": 5}),
        ]:
            state = env.state()
            if key == "objects":
                del state[key]
            else:
                state[key] = val
            raises(lambda: env.restore(state))
            env.reset()
    with Env(Config(chess=True, engine=engine, cameras=(), hz=15)) as env:
        t = []
        for j in range(10):
            t0 = clock()
            o, i = env.reset()
            t.append((clock() - t0) * 1000)
            for k in range(3):
                o, r, done, limit, i = env.step()
            now = np.stack([np.r_[v["pose"].ravel(), v["velocity"]] for v in i["objects"].values()])
            if j:
                near(now, first)
            else:
                first = now
        print(engine, "reset median ms", np.median(t[1:]))
    data = dict(trials=tests, steps_each=120, resets_ms=t, repeats=10)
    write(RESULT / ("mechanics-" + engine + ".json"), data)
    np.save(RESULT / ("slide-" + engine + ".npy"), runs)
    return np.array(runs)


if __name__ == "__main__":
    engines = sys.argv[1:] or ["mujoco", "isaac"]
    result = [mechanics(e) for e in engines]
    if len(result) == 2:
        v = np.abs(result[0] - result[1])
        write(
            RESULT / "slide-pair.json",
            dict(
                position_max_mm=float(1000 * np.max(np.linalg.norm(v[:, :, :3], axis=2))),
                velocity_max_m_s=float(np.max(np.linalg.norm(v[:, :, 3:], axis=2))),
                final_position_delta_mm=(v[:, -1, :3] * 1000).tolist(),
            ),
        )
