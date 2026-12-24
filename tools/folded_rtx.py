from tools.folded import *
from sorbonne.kit import Kit


def run(mode):
    c = Config(engine="isaac", quality=mode, robot=True, cameras=(K,), chess=False)
    kit = Kit(c, render=True, low_latency=True)
    ids = [0, 24, 65, 112, 180, 245]
    try:
        kit.call("visual", {}, mode, False, {K: rig})
        kit.call("gfx_folded", list(extras()))
        if mode in CUDA_MODES:
            # Fetch the same pinhole image as the host modes. Evaluate the
            # 8x4 camera calibration separately on reserved timeline poses.
            kit.call(
                "gfx_calibration",
                {
                    K: (
                        np.dstack([xx, yy]),
                        np.tile(np.arange(256, dtype="u1")[:, None], (1, 3)),
                        np.zeros(12, "f"),
                    )
                },
            )
        for i in [*ids, *range(246)]:
            p = rawpath(mode, i)
            if p.exists():
                continue
            raw, dt = kit.call("gfx_capture", *motion(i))
            if mode in CUDA_MODES:
                raw, _ = kit.call("gfx_pinholes")
            a = raw[K][:, :, :3]
            if a.shape[:2] != (H, W):
                a = cv.resize(a, (W, H), interpolation=cv.INTER_LINEAR)
            assert a.shape == (480, 640, 3) and 15 < a.mean() < 242
            put(p, a)
            if i == 245:
                compare(mode, ids)
            if i % 20 == 0:
                print(i, dt, float(raw[K][:, :, :3].mean()))
        compare(mode, ids)
    finally:
        kit.close()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "rtx")
