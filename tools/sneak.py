"""Direct comparisons of synchronized renders. Save unannotated RGBs separately."""

from tools.plate import *
from sorbonne.optics import Response
from sorbonne.render import CameraResponse
import sys

D = RESULT / "preview-compare"


def build(direct, idx):
    # The first contact sheet predates the final build. One frame from the same
    # logged 15 Hz pose stream across different backends and interpolated timestamps.
    active = ROOT if direct else ROOT.parent / "v3"
    early = ROOT if direct else ROOT.parent.parent

    def load(engine, mode, k):
        base = early if mode in ("cycles", "fast", "cycles-preview") else active
        root = base / "results/bench" / engine / mode
        meta = read(root / "metrics.json")
        with np.load(root / f"motion/{idx:02d}.npz") as src:
            raw = src["raw_" + k]
            obs = src[k]
            if not direct and base == active:
                profile = read(base / f"results/fit/optics/{mode}-on/chosen.json")
                if k in profile:
                    obs = Response(CameraResponse(k), profile[k])(raw)
            return obs, raw, meta["statistics"]["motion"]["full"]["p50"], src["q"]

    modes = [
        ("real", None, "Recording"),
        ("mj", "mujoco", "MuJoCo"),
        ("studio", "isaac", "Studio  /  GL"),
        ("rtx-live", "isaac", "RTX Live  /  half"),
        ("rtx-now", "isaac", "RTX Now  /  full"),
        ("cycles", "isaac", "Cycles  /  28 spp"),
    ]
    row = read(RESULT / "motion/003656/sequence.json")["rows"][idx]
    f = D / f"{idx:02d}"
    for cam in C:
        tiles = []
        for mode, engine, title in modes:
            if mode == "real":
                rgb = img(RESULT / f"motion/003656/real/{idx:02d}/{cam}.png")
                sub = "003656   /   LED on"
            else:
                rgb, raw, tau, q = load(engine, mode, cam)
                assert np.max(abs(q - row["q"])) < 1e-7
                put(f / "images" / f"{mode}-{cam}-raw.jpg", raw, 94)
                sub = f"{tau:.1f} ms" if tau < 1000 else f"{tau / 1e3:.2f} s"
            put(f / "images" / f"{mode}-{cam}.jpg", rgb, 94)
            w = 560
            h = int(round(w * rgb.shape[0] / rgb.shape[1]))
            tile = np.full((h + 46, w + 6, 3), [19, 25, 32], dtype="u1")
            tile[41 : 41 + h, 3:-3] = cv.resize(rgb, (w, h), interpolation=cv.INTER_AREA)
            cv.putText(
                tile,
                title,
                (14, 27),
                0,
                0.61,
                (240, 246, 250) if engine else (98, 226, 194),
                1,
                cv.LINE_AA,
            )
            t = cv.getTextSize(sub, 0, 0.50, 1)[0]
            cv.putText(tile, sub, (w - t[0] - 10, 26), 0, 0.50, (167, 190, 207), 1, cv.LINE_AA)
            tiles.append(tile)
        put(f / (cam + ".jpg"), np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:]))), 92)
    write(f / "frame.json", row)
    print(f, flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s.isdigit():
            build("--direct" in sys.argv, int(s))
