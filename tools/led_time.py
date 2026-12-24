"""Two fixed strip ROIs on the opposed side views (camera field labels before swap).
Per frame minimum channel, line-minus-flank contrast, white support, absolute signal.
The wrist can move; wrist evidence is reported as time-specific, never used as a gate."""

from sorbonne.paths import *
import numpy as np, cv2 as cv, csv

cv.setNumThreads(1)
base = ROOT / "review"
items = read(base / "inventory.json")


def sample(a, j):
    # coordinates in the 360x240 preview, sampled from the original pixels.
    v = np.arange(3, 49)
    x = 275.0 - v * 0.337 if j == 0 else 95.0 + v * 0.218
    h, w = a.shape[:2]
    xp = np.round((x[:, None] + np.arange(-16, 17)[None, :]) * w / 360).astype(int)
    yp = np.round(v[:, None] * h / 240).astype(int)
    z = a[yp, xp, :].min(2)
    sig = z[:, 6:-6].max(1)
    bg = np.maximum(z[:, :6].mean(1), z[:, -6:].mean(1))
    return np.mean(sig), np.mean(sig - bg), np.mean(sig >= 229), np.mean(sig >= 245)


results = {}
for i in [58, 66, 74, 82, 90, 98, 106, 114, 122, 130, 135]:
    folder = Path(items[i]["path"]).parent.name
    views = {}
    for j in [0, 1]:
        name = items[i + j]["server"]
        cap = cv.VideoCapture(name)
        rows = []
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rows.append([n, cap.get(cv.CAP_PROP_POS_MSEC) / 1e3, *sample(frame, j)])
            n += 1
        cap.release()
        r = np.array(rows)
        np.savetxt(
            base / f"{i + j:04d}" / "line.csv",
            r,
            fmt="%.5f",
            header="frame,pts,signal,contrast,white229,white245",
            delimiter=",",
        )
        assert len(rows) == read(base / f"{i + j:04d}" / "result.json")["n"]
        summary = np.percentile(r[:, 2:], [0, 5, 50, 95, 100], axis=0).round(3)
        views[Path(name).stem] = dict(percentiles=summary.tolist(), count=n)
        print(
            i + j,
            summary[:, 0].astype(int).tolist(),
            summary[:, 1].astype(int).tolist(),
            summary[:, 2].round(2).tolist(),
        )
    results[folder] = views
write(base / "support.json", results)
