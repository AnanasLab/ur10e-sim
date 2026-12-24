"""Recheck both lights in the published runtime against independent retained captures.

The reference path supplies only the comparator data. All solver and renderer
resources and episode definitions must come from the runtime under test.
"""

from pathlib import Path
import argparse
import csv
import time
import numpy as np
from sorbonne import Config, Env, qualities, CAMERAS
from sorbonne.paths import read, write, RESULT, ROOT
from sorbonne.model import RIG
from tests.benchmark import state, equal, EPS_POS, EPS_VEL, mem

CASES = ("212636", "003656")


def errors(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == np.uint8
    diff = np.abs(a.astype(np.int16) - b)
    return float(np.mean(diff)), int(np.max(diff))


def trial(env, mode, case, reference):
    dataset = read(RESULT / "cases" / case / "case.json")
    engine = env.cfg.engine
    led = dataset["led"]
    t = time.perf_counter()
    env.configure_render(mode, led=led)
    image0, initial = env.reset(options=dataset["placement"])
    obs, reward, term, limit, info = env.step()
    assert reward == 0 and not term and not limit and info["led"] == led
    assert obs["tick"] == 16 and obs["frame_id"] == 1 and obs["time_s"] == 1 / 15
    assert info["contacts"] and info["tick"] == obs["tick"]
    assert len(obs["rgb"]) == (0 if mode == "off" else 4)
    d = reference / "paired" / engine / mode / case
    summary = read(d / "state.json")
    assert summary["names"] == sorted(info["objects"]) and summary["led"] == led
    delta = equal(state(info), np.load(d / "state.npy", allow_pickle=False))
    result = dict(engine=engine, mode=mode, case=case, led=led, contacts=len(info["contacts"]), **delta)
    assert delta["pose_max"] < EPS_POS and delta["velocity_max"] < EPS_VEL, (mode, case, delta)
    if mode == "off":
        assert not env.render(raw=True)
    else:
        raw = env.render(raw=True)
        again, _ = env.observe()
        assert again["tick"] == 16 and env.time == 1 / 15
        with np.load(d / "01.npz", allow_pickle=False) as ref:
            for k in CAMERAS:
                assert np.max(np.abs(ref["pose_" + k] - info["cameras"][k]["T"])) < 2.0e-6
                assert not obs["rgb"][k].flags.writeable and not raw[k].flags.writeable
                assert obs["rgb"][k].shape == tuple(RIG[k]["size"][::-1]) + (3,)
                assert np.array_equal(obs["rgb"][k], again["rgb"][k])
                assert obs["frames"][k] == {key: obs[key] for key in ("tick", "time_s", "frame_id")}
                for prefix, v in [("", obs["rgb"][k]), ("raw_", raw[k])]:
                    key = prefix + k
                    mae, peak = errors(v, ref[key])
                    assert v.std() > 8 and np.isfinite(mae), (key, mode, case)
                    result[key + "_mae"] = mae
                    result[key + "_max"] = peak
        result["worst_mae"] = max(v for k, v in result.items() if k.endswith("_mae"))
    result["elapsed_s"] = time.perf_counter() - t
    print(
        engine,
        mode,
        case,
        "pose",
        delta["pose_max"],
        "worst RGB",
        round(result.get("worst_mae", 0.0), 4),
        flush=True,
    )
    return result


def run(reference, dest):
    dest.mkdir(exist_ok=True, parents=True)
    items = []
    for engine in ("mujoco", "isaac"):
        with Env(Config(engine=engine, chess=True, quality="off", seed=1209)) as env:
            for mode in qualities(engine):
                result = [trial(env, mode, case, reference) for case in CASES]
                write(dest / (engine + "-" + mode + ".json"), result)
                items += result
        assert not mem()["children"]
    assert len(items) == 80 and sum("worst_mae" in r for r in items) == 76
    keys = list(dict.fromkeys(k for row in items for k in row))
    with (dest / "handoff.csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=keys)
        out.writeheader()
        out.writerows(items)
    summary = dict(
        root=str(ROOT),
        reference=str(reference),
        cases=len(items),
        rgb=sum("worst_mae" in r for r in items) * 8,
        worst_mae=max(x.get("worst_mae", 0.0) for x in items),
        max_pose=max(x["pose_max"] for x in items),
        max_velocity=max(x["velocity_max"] for x in items),
    )
    print(summary, flush=True)
    write(dest / "summary.json", summary)
    # This is a gross mismatch check. No bitwise guarantee for progressive RTX.
    assert summary["worst_mae"] < 8.0, sorted(
        ((x.get("worst_mae", 0), x["mode"], x["case"]) for x in items), reverse=True
    )[:6]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=RESULT)
    parser.add_argument("--dest", type=Path, default=RESULT / "handoff")
    args = parser.parse_args()
    run(args.reference.resolve(), args.dest.resolve())
