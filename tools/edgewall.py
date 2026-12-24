"""Do distant reconstructed facets still overlap the baked east wall?"""

from tools.surfaces import *
from sorbonne import native, gl
import sorbonne.surround as surround

D = DEST / "edgewall"


def run():
    old = surround.trim_triangles
    summary = []
    for mode in ("mj", "fast"):
        tests = [Regions(mode, i) for i in (False, True)]
        for threshold in (0.082, 0.112, 0.14, 0.164):

            def filt(mesh, cut):
                y = old(mesh, cut)
                data = y["data"].reshape(-1, 3, 8)
                middle = data[:, :, :3].mean(1)
                ok = (middle[:, 0] <= 1.044 - threshold) | (middle[:, 2] < -0.48)
                y["data"] = data[ok].reshape(-1, 8)
                return y

            surround.trim_triangles = filt
            for s in tests:
                cfg = Config(engine="mujoco", chess=True, quality=mode, led=s.led)
                r = (native.Native if mode == "mj" else gl.Raster)(cfg, mode, cfg.led)
                try:
                    q = s.q
                    r.reset(q["specs"])
                    x, _ = r.capture(q["links"], q["cams"], q["specs"])
                    z = s.score(x)
                    k = "right"
                    b = convert(mode, s.led, k)(x[k], None)
                    col = s.source[k]
                    f = load(s.id, k)[0]
                    target = (f == 0) & (np.indices(f.shape)[0] < 200)
                    metrics = z["avg"]
                    row = dict(
                        mode=mode,
                        thresh=threshold,
                        led=s.led,
                        room=metrics["room"],
                        noise=metrics["noise"],
                        right=np.mean(cv.absdiff(b, col)[target]),
                        right_dark=np.mean(b.mean(2)[target] < 88),
                    )
                    summary.append(row)
                    print(mode, threshold, s.led, np.round(list(row.values())[3:], 3), flush=True)
                    put(D / f"{mode}-{threshold:.3f}-{int(s.led)}.jpg", b[:206], 97)
                finally:
                    r.close()
    write(D / "sweep.json", plain(summary))
    panels = []
    lbl = []
    for m in ["mj", "fast"]:
        for led in [0, 1]:
            for t in (0.082, 0.112, 0.14, 0.164):
                lbl.append(f"{m}-{led} {t:.3f}m")
                panels.append(img(D / f"{m}-{t:.3f}-{led}.jpg"))
    montage(panels, lbl, D / "compare.jpg", 4, 108, 334)


if __name__ == "__main__":
    run()
