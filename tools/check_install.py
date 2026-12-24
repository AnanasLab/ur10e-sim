"""Read back the assets and local native extensions in the exact Python installation."""

from sorbonne import *
from sorbonne.paths import *
from sorbonne.visual import records
from sorbonne.render import CameraResponse
from sorbonne.gl import gl
from sorbonne.mj import mj
import numpy as np, sys, platform, ctypes
from pathlib import Path
import subprocess


def run():
    report = dict(
        root=str(ROOT),
        python=sys.version,
        interpreter=sys.executable,
        platform=platform.platform(),
        mujoco=mj.__version__,
        moderngl=gl.__version__,
        isaac=str(APP),
        blender=str(BLENDER),
    )
    report.update(
        isaac_version=(APP.parent / "VERSION").read_text().strip()
        if (APP.parent / "VERSION").is_file()
        else None,
        blender_exists=BLENDER.is_file(),
        isaac_exists=APP.is_file(),
    )
    try:
        report["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        report["gpu"] = None
    req = [
        "scene.json",
        "rig.json",
        "table.json",
        "stand.json",
        "pieces.json",
        "visual.pkl",
        "extrinsics.json",
        "robot.json",
        "rgb.so",
        "optics.so",
        "heads.npy",
        "leap/hulls.json",
        "leap/meshes.json",
        "shields/brackets.png",
        "light.json",
        "light-mj.json",
        "light-raster.json",
        "light-studio.json",
        "light-cycles.json",
        "surround/proxy.pkl",
        "surround/field.npy",
        "surround/gaussian.npz",
        "replay.json",
    ]
    for k in req:
        assert (ART / k).stat().st_size > 0, k
    assert (USD / "PhysicalChess.usdc").is_file() and (USD / "textures/Veneer.png").is_file()
    report["missing_profiles"] = []
    for mode in qualities():
        if mode == "off":
            continue
        for state in ("on", "off"):
            name = f"{mode}-{state}.json"
            path = ART / "response" / name
            if not path.exists() or not (ART / "optics" / name).exists():
                report["missing_profiles"].append(name)
                continue
            profile = read(ART / "optics" / name)
            assert profile, name
            data = read(path)
            assert set(data) == set(CAMERAS) and all(
                np.asarray(y).shape == (256, 3) for y in data.values()
            )
    for k in CAMERAS:
        fn = CameraResponse(k)
        assert np.all(fn.lut >= 0)
    with Env(Config(robot=False, objects=(block(),))) as env:
        init = env.reset()[1]
        z = init["objects"]["block"]["pose"][2, 3]
        for j in range(15):
            obs, _, _, _, info = env.step()
        assert (
            info["contacts"]
            and obs["tick"] == 240
            and z - info["objects"]["block"]["pose"][2, 3] > 0.14
        )
        report["drop_tick"] = obs["tick"]
    write(RESULT / "install.json", report)
    for k, v in report.items():
        print(k, v)
    assert not report["missing_profiles"], report["missing_profiles"]


if __name__ == "__main__":
    run()
