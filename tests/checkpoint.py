"""Compare native restore with replay and a live, uninterrupted trajectory."""

from pathlib import Path
import numpy as np
from time import perf_counter as clock
import sys
from sorbonne import Config, Env, Q0, block, sphere, table_pose, at_table, load_state, save_state
from sorbonne.paths import read, write, RESULT, ART
from sorbonne.cycles import plain
from copy import deepcopy

D = RESULT / "checkpoints"


def flat(env):
    info = env.diagnostics()
    vec = [np.array([info["tick"], info["solver_time"]])]
    if info["robot"]:
        r = info["robot"]
        vec.extend((r["q"], r["qd"], [r["pre"], r["gap_m"]]))
    for t in info["links"].values():
        vec.append(t)
    for r in info["cameras"].values():
        vec.append(r["T"])
    for obj in info["objects"].values():
        vec.extend((obj["pose"], obj["velocity"]))
    contacts = []
    for q in info["contacts"]:
        contacts.append((q["a"], q["b"]))
        vec.extend((q["pos"], q["normal"], [q["normal_N"], q["separation"]]))
    cache = env.backend.checkpoint()
    vec.append(cache["integration"])
    return contacts, np.concatenate([np.ravel(v) for v in vec])


def trace(env, commands):
    out = [flat(env)]
    for cmd in commands:
        env.step(cmd)
        out.append(flat(env))
    return out


def compare(ref, alt):
    assert len(ref) == len(alt)
    delta = 0.0
    for i, ((a, u), (b, v)) in enumerate(zip(ref, alt)):
        assert a == b, (i, "contact pairs")
        gap = float(np.max(abs(u - v)))
        assert np.isfinite(gap) and gap < 1e-10, (i, gap)
        delta = max(delta, gap)
    return delta


def exercise(tag, config, opts, commands, following):
    with Env(config) as env:
        env.reset(options=opts)
        for cmd in commands:
            env.step(cmd)
        f = D / (tag + ".episode")
        cached = env.state()
        sha = env.save(f)
        uncached = env.state(cache=False)
        assert not "checkpoint" in uncached
        start = clock()
        live = trace(env, following)
        runtime = clock() - start
        result = dict(
            tag=tag,
            sha=sha,
            bytes=f.stat().st_size,
            steps=len(commands),
            continue_n=len(following),
            follow_s=runtime,
            cases=[],
        )
    with Env(config) as e:
        bad = deepcopy(cached)
        bad["checkpoint"]["integration"][0] += 1.0
        for mode, state, force in [
            ("file", f, False),
            ("memory", cached, False),
            ("old-log", uncached, False),
            ("forced", cached, True),
            ("damaged-cache", bad, False),
        ]:
            start = clock()
            _, info = e.restore(state, replay=force)
            elapsed = clock() - start
            method = info["restored_by"]
            assert method == ("mjSTATE_INTEGRATION" if mode in ("file", "memory") else "replay"), (
                tag,
                mode,
                method,
            )
            score = compare(live, trace(e, following))
            result["cases"].append(dict(mode=mode, method=method, load_s=elapsed, peak=score))
    return result


def short():
    r = read(ART / "replay.json")
    cmd = r["actions"]
    a = table_pose()
    cam = np.eye(4)
    cam[0, 3] = 0.002
    objs = (
        block("test", pose=table_pose(0.31, 0.1, 0.041), velocity=[0.24, 0.04, -0.2, 0.0, 0.2, 0.1]),
        sphere(
            "orb", at_table(-0.26, 0.04, 0.143), radius=0.013, velocity=[-0.36, 0.23, 0, 1.3, 0.0, 0.6]
        ),
    )
    cases = [
        ("empty", Config(robot=False), {}, [], [None] * 4),
        ("reset", Config(chess=True), r["initial"], [], cmd),
        ("active", Config(chess=True), r["initial"], cmd[:9], cmd[9:] + [None] * 13),
        (
            "with-camera",
            Config(chess=True),
            r["initial"],
            cmd[:4] + [dict(cameras={"left": cam})] * 4,
            cmd[4:],
        ),
        ("free", Config(robot=False, objects=objs), {}, [None] * 2, [None] * 26),
        ("fast", Config(objects=objs, physics_hz=960), {}, cmd[:6], cmd[6:] + [None] * 2),
        ("rest", Config(objects=objs), {}, [None] * 50, [None] * 41),
    ]
    data = []
    for args in cases:
        row = exercise(*args)
        data.append(row)
        print(row["tag"], row["bytes"], max(q["peak"] for q in row["cases"]), flush=True)
        write(D / "checks.json", plain(data))


def long(f):
    r = read(ART / "replay.json")
    commands = r["actions"] + [None] * 30
    cached = D / "extended.episode"
    config = Config(chess=True)
    with Env(config) as env:
        env.reset()
        t = clock()
        _, info = env.restore(f, replay=True)
        replay_s = clock() - t
        assert info["tick"] == 9060 * 16 and info["restored_by"] == "replay"
        t = clock()
        sha = env.save(cached)
        save_s = clock() - t
        target = trace(env, commands)
    loads = []
    results = []
    for i in range(3):
        with Env(config) as e:
            t = clock()
            _, summary = e.restore(cached)
            loads.append(clock() - t)
            assert summary["restored_by"] == "mjSTATE_INTEGRATION"
            results.append(compare(target, trace(e, commands)))
    summary = dict(
        steps=info["frame_id"],
        steps_after=len(commands),
        replay_s=replay_s,
        loads_s=loads,
        save_s=save_s,
        new_bytes=cached.stat().st_size,
        log_bytes=Path(f).stat().st_size,
        digest=sha,
        errors=results,
    )
    print(summary)
    write(D / "long.json", plain(summary))


if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        long(sys.argv[1])
    else:
        short()
