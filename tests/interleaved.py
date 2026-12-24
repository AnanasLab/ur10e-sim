"""Independent Env lifetimes sharing a Python process and calling thread, including out-of-order close."""

from sorbonne import *
from sorbonne.paths import *
from tests.benchmark import state, equal
from tests.lifecycle import clean
from contextlib import ExitStack
from dataclasses import replace
import numpy as np, hashlib, sys


def digest(o):
    return {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in o["rgb"].items()}


def run(pair):
    results = []

    def config(engine, mode, seed, side):
        return Config(
            engine=engine,
            quality=mode,
            seed=seed,
            led=side > 0,
            cameras=("wrist", "left" if side > 0 else "right"),
            objects=(block("test", xyz=at_table(0.227, side * 0.098, 0.18)),),
        )

    a, b = pair
    setup = [config(*a, 720, 1), config(*b, 904, -1)]
    samples = []
    for i, conf in enumerate(setup):
        actions = [
            dict(q=Q0 + [0.028 * np.sin(0.4 * j + i), 0, 0, 0, 0, 0], pre=(20 + j * 3) % 230)
            for j in range(22)
        ]
        with Env(replace(conf, quality="off")) as e:
            trace = [state(e.reset()[1])] + [state(e.step(x)[-1]) for x in actions]
        samples.append((actions, trace))
    before = clean()
    with ExitStack() as stack:
        runs = [stack.enter_context(Env(c)) for c in setup]
        history = [[], []]
        starts = []
        old = []
        for i, e in enumerate(runs):
            obs, info = e.reset()
            assert tuple(obs["rgb"]) == setup[i].cameras
            history[i].append(state(info))
            old.append(obs)
            starts.append(digest(obs))

        def step(i, j):
            o, _, _, _, info = runs[i].step(samples[i][0][j])
            assert o["frame_id"] == j + 1 and o["tick"] == 16 * (j + 1)
            assert all(float(v.std()) > 13.0 for v in o["rgb"].values())
            assert tuple(o["rgb"]) == setup[i].cameras
            if j in (3, 9, 15):
                assert digest(o) != starts[i] and digest(o) == digest(runs[i].observe()[0])
            history[i].append(state(info))

        for j in range(16):
            step(0, j)
            step(1, j)
            assert runs[0].diagnostics()["frame_id"] == j + 1
        runs[0].close()
        for j in range(16, 22):
            step(1, j)
        with Env(setup[0]) as e:
            o, _ = e.reset()
            # Repeat by image for deterministic rasterisation, and by exposure and silhouette for RTX.
            delta = {
                k: float(np.mean(abs(v.astype("f") - old[0]["rgb"][k]))) for k, v in o["rgb"].items()
            }
            assert max(delta.values()) < (5.0 if a[1].startswith("rtx") else 0.03), delta
            for j in range(3):
                e.step(samples[0][0][j])
            runs[1].close()
            assert e.step(samples[0][0][3])[0]["tick"] == 64
        for i, h in enumerate(history):
            stats = equal(h, samples[i][1][: len(h)])
            assert stats["pose_max"] < 2e-6 and stats["velocity_max"] < 2e-5
            assert digest(old[i]) == starts[i]
            results.append(
                dict(engine=setup[i].engine, mode=setup[i].quality, total=len(h) - 1, **stats)
            )
    after = clean()
    assert not after["current"] and not after["children"], after
    result = dict(pair=pair, before=before, after=after, checks=results, repeat_mae=delta)
    dest = RESULT / "lifecycle"
    dest.mkdir(parents=True, exist_ok=True)
    name = "interleave-" + "-".join(q[1] for q in pair)
    write(dest / (name + ".json"), result)
    print(name, delta, results, flush=True)


if __name__ == "__main__":
    run([("mujoco", "mj"), ("isaac", "studio")])
    run([("mujoco", "fast"), ("mujoco", "mj")])
    run([("isaac", "rtx-speed"), ("mujoco", "fast")])
