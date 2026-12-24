"""One command for the same headless scenarios in either simulator."""

from . import Config, Env, CAMERAS, block, sphere, at_table, load_state
from .model import CYCLES_MODES, NATIVE_MODES, RAY_MODES, RASTER_MODES
from .paths import ART, read
import argparse
from pathlib import Path
import numpy as np
from time import perf_counter
import json


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: _jsonable(y) for k, y in x.items()}
    if isinstance(x, (tuple, list)):
        return [_jsonable(y) for y in x]
    return x


def parser():
    p = argparse.ArgumentParser(
        description="Headless Sorbonne. All positions are in metres, q in radians."
    )
    p.add_argument(
        "--config",
        type=Path,
        help="Read a Config JSON. Solver, cameras, rates, lights and quality can be overridden.",
    )
    p.add_argument("--engine", choices=("mujoco", "isaac"))
    p.add_argument("--scene", choices=("empty", "stand", "drop", "chess", "replay"))
    p.add_argument(
        "--quality", choices=("off", *NATIVE_MODES, *RASTER_MODES, *RAY_MODES, *CYCLES_MODES)
    )
    p.add_argument("--camera", dest="cameras", nargs="+", choices=CAMERAS)
    p.add_argument("--led", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--seed", type=int)
    p.add_argument("--hz", type=int)
    p.add_argument("--physics-hz", type=int)
    p.add_argument("--steps", type=int, help="By default run one second of simulation.")
    p.add_argument("--save", type=Path, help="Episode file, including the complete command log.")
    p.add_argument(
        "--restore",
        type=Path,
        help="Resume from an episode with the same solver, scene type and rates.",
    )
    p.add_argument(
        "--output", type=Path, help="Save final observations, raw buffers and diagnostics here."
    )
    p.add_argument(
        "--every",
        type=int,
        default=0,
        help="Also save one frame set every N steps including reset (requires --output).",
    )
    return p


def frames(folder, env, obs, info):
    folder.mkdir(exist_ok=True, parents=True)
    if obs["rgb"]:
        from PIL import Image

        for key, v in env.render(raw=True).items():
            Image.fromarray(v).save(folder / (key + "-raw.png"))
        for key, v in obs["rgb"].items():
            Image.fromarray(v).save(folder / (key + ".png"))
    record = dict(observation={k: v for k, v in obs.items() if k != "rgb"}, info=info)
    (folder / "state.json").write_text(
        json.dumps(_jsonable(record), ensure_ascii=False, indent=2, allow_nan=False)
    )


def main():
    p = parser()
    a = p.parse_args()
    if a.config is not None and a.scene is not None:
        p.error("Choose a scene preset or a JSON config")
    program = Config.load(a.config) if a.config else Config(seed=1209)
    a.scene = a.scene or ("config" if a.config else "drop")
    for key in ("engine", "quality", "cameras", "seed", "hz", "physics_hz"):
        if getattr(a, key) is None:
            setattr(a, key, getattr(program, key))
    steps = a.hz if a.steps is None else a.steps
    replay = a.scene == "replay"
    if steps < 0 or a.every < 0:
        p.error("step counts must be nonnegative")
    if a.every and a.output is None:
        p.error("--every requires --output")
    if replay and a.hz != 15:
        p.error("The supplied recorded commands are sampled at 15 Hz.")
    led = (replay or program.led) if a.led is None else a.led
    props = program.objects
    if a.scene == "drop":
        props = (block(xyz=at_table(0.23, 0.05, 0.22)), sphere(xyz=at_table(-0.19, -0.04, 0.15)))
    cfg = Config(
        engine=a.engine,
        robot=program.robot and a.scene != "empty",
        chess=program.chess or replay or a.scene == "chess",
        objects=props,
        quality=a.quality,
        cameras=tuple(a.cameras),
        seed=a.seed,
        led=led,
        hz=a.hz,
        physics_hz=a.physics_hz,
    )
    data = read(ART / "replay.json") if replay else {}
    with Env(cfg) as env:
        if a.restore:
            obs, info = env.restore(a.restore)
        else:
            obs, info = env.reset(options=data.get("initial"))

        def save():
            if a.output:
                frames(a.output / ("%06d" % obs["frame_id"]), env, obs, info)

        if a.every:
            save()
        elapsed = 0.0
        for j in range(steps):
            i = obs["frame_id"]
            cmd = data["actions"][i] if replay and i < len(data["actions"]) else None
            before = perf_counter()
            obs, reward, terminated, truncated, info = env.step(cmd)
            elapsed += perf_counter() - before
            if a.every and (j + 1) % a.every == 0:
                save()
            if terminated or truncated:
                break
        if not a.every or steps % a.every:
            save()
        digest = env.save(a.save) if a.save else None
        print(
            json.dumps(
                _jsonable(
                    dict(
                        engine=cfg.engine,
                        scene=a.scene,
                        quality=cfg.quality,
                        led=led,
                        time_s=obs["time_s"],
                        tick=obs["tick"],
                        frame_id=obs["frame_id"],
                        objects=len(info["objects"]),
                        contacts=len(info["contacts"]),
                        rgb={k: v.shape for k, v in obs["rgb"].items()},
                        gap_m=obs.get("gap_m"),
                        step_wall_s=round(elapsed, 4),
                        snapshot_sha256=digest,
                    )
                )
            )
        )


if __name__ == "__main__":
    main()
