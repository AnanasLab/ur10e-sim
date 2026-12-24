"""Photometric check of short or unusually exposed series without training on these images."""

from tools.plate import *
from sorbonne.cycles import plain
from pathlib import Path
import cv2 as cv

base = ROOT / "review"
items = read(base / "inventory.json")


def ray(j, shape, correction=0):
    v = np.arange(3, 49)
    xx = 275.0 - v * 0.337 if j == 0 else 95.0 + v * 0.218
    h, w = shape[:2]
    xp = np.round((xx[:, None] + correction + np.arange(-16, 17)[None, :]) * w / 360).astype(int)
    yp = np.round(v[:, None] * h / 240).astype(int)
    return xp, yp


def signal(a, j, correction=0):
    x, y = ray(j, a.shape, correction)
    z = a[y, x, :].min(2)
    sig = z[:, 6:-6].max(1)
    bg = np.maximum(z[:, :6].mean(1), z[:, -6:].mean(1))
    return np.array(
        [
            np.mean(sig),
            np.mean(sig - bg),
            np.mean(sig >= 229),
            np.mean(sig >= 245),
            a.mean(),
            np.mean(a.min(2) > 245),
        ]
    )


def run():
    views = []
    text = []
    rows = []
    for i, j, flip in [
        (0, 0, 1),
        (1, 1, 1),
        (9, 0, 0),
        (11, 0, 0),
        (41, 0, 0),
        (43, 0, 0),
        (90, 0, 0),
        (91, 1, 0),
        (106, 0, 0),
        (107, 1, 0),
        (141, 0, 0),
        (147, 0, 0),
        (149, 0, 0),
        (151, 0, 0),
        (155, 0, 0),
    ]:
        cap = cv.VideoCapture(items[i]["server"])
        ts = []
        frames = []
        n = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        while True:
            ok, a = cap.read()
            if not ok:
                break
            if flip:
                a = cv.flip(a, -1)
            t = cap.get(cv.CAP_PROP_POS_MSEC) / 1000.0
            frame = len(ts)
            if frame in [0, min(7, max(2, n // 2)), n - 1]:
                frames.append((frame, t, a))
            ts.append((t, *signal(a, j)))
        cap.release()
        values = np.asarray(ts)
        z = values[np.arange(len(ts)) >= min(4, len(ts) // 2)]
        descr = dict(
            id=i,
            k=j,
            flip=flip,
            n=len(ts),
            median=np.median(z[:, 1:], 0),
            p5=np.percentile(z[:, 1:], 5, 0),
            p95=np.percentile(z[:, 1:], 95, 0),
            first=values[0],
            last=values[-1],
        )
        print(i, "signal flank frac229 frac245 mean clip", np.round(descr["median"], 3))
        rows.append(descr)
        for f, t, a in frames:
            draw = cv.resize(a, (360, 240))
            x, y = ray(j, draw.shape)
            for ii in (6, -6):
                xx = np.stack((x[:, ii], y[:, 0]), 1)
                cv.polylines(draw, [xx.astype("i")], False, (0, 255, 90), 1, cv.LINE_AA)
            views.append(draw[:, :, ::-1].copy())
            text.append("#%d  %.2f" % (i, t))
    write(base / "ambiguous-signals.json", plain(rows))
    for j in range(0, len(views), 15):
        montage(
            views[j : j + 15],
            text[j : j + 15],
            base / ("uncertain-" + str(j // 15) + ".jpg"),
            3,
            217,
            326,
        )


if __name__ == "__main__":
    run()
