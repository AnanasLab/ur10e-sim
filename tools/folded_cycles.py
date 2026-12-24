"""Calibrated single-shoulder light validation in Blender. Uses actual 8x4 object geometry."""

from tools.folded import *
from sorbonne.cycles import Cycles, plain


def run(mode, smoke=False):
    cfg = Config(robot=True, cameras=(K,), chess=False, quality=mode)
    r = Cycles(cfg, mode, False)
    try:
        r.reset({})
        r.call(
            "folded",
            plain(rig),
            [
                (
                    m["owner"],
                    dict(material=m["material"], diffuse=m["diffuse"], rough=m["rough"]),
                    m["data"].tobytes(),
                )
                for m in extras()
                if m["owner"]
            ],
        )
        ids = [0, 24, 65, 112, 180, 245]
        for i in [*ids, *([] if smoke else range(246))]:
            dst = rawpath(mode, i)
            if dst.is_file():
                continue
            raw, dt = r.capture(*motion(i))
            a = raw[K]
            assert a.shape == (480, 640, 3) and 20 < a.mean() < 233
            put(dst, a)
            print(i, round(a.mean(), 3), round(dt["render"], 4), flush=True)
            if i == 245:
                compare(mode, ids)
        compare(mode, ids)
    finally:
        r.close()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "cycles", "--test" in sys.argv)
