"""Run as .venv/bin/python -m tests.physics [number of observations]."""

from sorbonne import *
from sorbonne.model import *
import os, psutil, gc, time, sys, pickle, hashlib
from examples.drop import Drop


def mem():
    p = psutil.Process()
    return round(
        sum(x.memory_info().rss for x in [p, *p.children(recursive=True)] if x.is_running()) / 2**20, 3
    )


def one(e, n, report):
    def reset(seed=17, objects=None):
        opts = {} if objects is None else dict(objects=objects)
        return e.reset(seed=seed, options=opts)

    def fall():
        o, i = reset()
        p = [i["objects"]["block"]["pose"][:3, 3]]
        for k in range(10):
            o, r, t, l, i = e.step()
            assert (o["tick"], o["frame_id"], o["time_s"]) == ((k + 1) * 16, k + 1, (k + 1) / 15)
            assert not o["rgb"] and not l and t == (k == 9)
            p.append(i["objects"]["block"]["pose"][:3, 3])
        assert r == 1 and i["contacts"]
        return np.array(p)

    trials = [fall() for _ in range(3)]
    p = trials[0]
    dev = np.max(abs(np.array(trials) - p))
    assert dev < 1e-6
    height = lambda p: (p - TABLE["center"]) @ np.asarray(TABLE["Q"])[:, 2]
    dz = p[2, 2] - p[0, 2] + 9.81 * 32 * 33 / (2 * 240**2)
    assert abs(dz) < 1.0e-5 and abs(height(p[-1]) - 0.02) < 0.0008
    report.update(fall=p.tolist(), repeat_max_m=float(dev), z_error_m=dz, support_m=height(p[-1]))
    reset()
    e.step()
    saved = pickle.loads(pickle.dumps(e.state()))

    def trace():
        xs = []
        for i in range(12):
            q = Q0.copy()
            q[0] += 0.01 * (i + 1)
            o, r, t, l, info = e.step(dict(q=q, pre=i * 22))
            xs.append(
                np.r_[
                    info["objects"]["block"]["pose"].ravel(),
                    o["gap_m"],
                    r,
                    t,
                    info["cameras"]["wrist"]["T"].ravel(),
                ]
            )
        return np.array(xs)

    x = trace()
    e.reset(seed=4)
    e.restore(saved)
    err = np.max(np.abs(trace() - x))
    report["restore_error"] = float(err)
    assert err < 2e-6
    assert np.linalg.norm(x[0, -16:] - x[-1, -16:]) > 0.1 and x[0, 16] > x[-1, 16] + 0.09
    print("fall", report)
    o, i = reset(
        objects=[
            dict(
                name="ball",
                kind="sphere",
                size=0.025,
                pos=at_table(0.15, 0, 0.1),
                velocity=[0.01, 0, 0, 0, 0, 0],
            )
        ]
    )
    assert abs(i["objects"]["ball"]["velocity"][0] - 0.01) < 1e-6
    e.task = Task()
    e.reset(options={"objects": [block()]})
    for _ in range(60):
        e.step()
    gc.collect()
    report["memory_mib"] = [mem()]
    pos = []
    start = time.perf_counter()
    for i in range(n):
        obs, r, t, l, info = e.step()
        pos.append(info["objects"]["block"]["pose"][:3, 3])
        if (i + 1) % max(1, n // 10) == 0:
            report["memory_mib"].append(mem())
    report.update(
        steps=n,
        ticks=obs["tick"],
        duration_s=n / 15,
        wall_s=time.perf_counter() - start,
        clock_drift_s=info["solver_time"] - obs["time_s"],
        stable_max_m=float(np.max(np.linalg.norm(np.array(pos) - pos[0], axis=1))),
    )
    if "physics_events" in info:
        report.update(
            callback_count=info["physics_events"],
            callback_elapsed_s=info["callback_time"],
            callback_drift_s=info["callback_time"] - obs["time_s"],
        )
        assert info["physics_events"] == obs["tick"] and abs(report["callback_drift_s"]) < 0.0001
    print("long", report["memory_mib"], report["stable_max_m"], report["clock_drift_s"])
    assert abs(report["clock_drift_s"]) < 1e-5 and report["stable_max_m"] < 0.002
    reset(objects=[])
    for j in range(5):
        assert not e.step()[4]["objects"]


def check(engine, n):
    print(engine)
    res = {"engine": engine, "before_mib": mem()}
    with Env(Config(engine=engine), Drop()) as env:
        pid = env.client.proc.pid if env.client else None
        one(env, n, res)
    gc.collect()
    res.update(after_mib=mem(), worker_gone=not pid or not psutil.pid_exists(pid))
    assert res["worker_gone"]
    write(RESULT / f"physics-{engine}.json", res)
    with Env(Config(engine=engine, chess=True)) as e:
        o, i = e.reset()
        x0 = np.array([v["pose"][:3, 3] for k, v in i["objects"].items() if k.startswith("piece")])
        if engine == "mujoco":
            from sorbonne.mj import compile_xml

            (ART / "chess.xml").write_text(compile_xml(e.cfg, e.specs, e.links)[0])
        else:
            e.client.call("export", "chess")
        for j in range(60):
            info = e.step()[4]
            if j in [0, 14, 59]:
                current = [v["pose"] for k, v in info["objects"].items() if k.startswith("piece")]
                x = np.array([p[:3, 3] for p in current])
                upright = min(p[2, 2] for p in current)
                res["chess" + str(j + 1)] = dict(
                    max_shift_m=float(np.linalg.norm(x - x0, axis=1).max()),
                    upright=float(upright),
                    contacts=len(info["contacts"]),
                )
                print("chess", j, res["chess" + str(j + 1)])
        assert (
            len(current) == 32
            and upright > 0.995
            and np.linalg.norm(x - x0, axis=1).max() < 0.002
            and len(info["contacts"]) >= 32
        )
    res["recreate"] = True
    write(RESULT / f"physics-{engine}.json", res)


if __name__ == "__main__":
    engines = sys.argv[2:] or ["mujoco", "isaac"]
    for k in engines:
        check(k, int(sys.argv[1]) if len(sys.argv) > 1 else 9000)
    if len(engines) == 2:
        a, b = [read(RESULT / f"physics-{k}.json") for k in engines]
        d = np.linalg.norm(np.subtract(a["fall"], b["fall"]), axis=1)
        write(
            RESULT / "pair.json",
            dict(
                fall_max_mm=1000 * d.max(),
                fall_final_mm=1000 * d[-1],
                fall_rms_mm=1000 * np.sqrt(np.mean(d**2)),
            ),
        )
