"""Calibrated motion of the native MuJoCo camera on the folded-board timelapse."""

from tools.folded import *
from sorbonne.native import Native, make


def run(mode):
    cfg = Config(robot=True, cameras=(K,), chess=False)
    m = Native(cfg, mode, False)
    m.rig = {K: rig}
    meshes = [*records(cfg, {}), *extras()]
    m.load(make(cfg, motion(0)[-1], meshes))
    try:
        for i in range(len(poses)):
            links, cams, specs = motion(i)
            raw, dt = m.capture(links, cams, specs)
            a = raw[K]
            if a.shape[:2] != (H, W):
                a = cv.resize(a, (W, H))
            put(rawpath(mode, i), a)
        compare(mode, [0, 24, 65, 112, 180, 245])
    finally:
        m.close()


if __name__ == "__main__":
    for mode in sys.argv[1:] or ["mj"]:
        run(mode)
