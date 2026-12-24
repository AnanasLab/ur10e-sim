"""Rectification by known pose, intrinsic matrix and Brown coefficients. No image alignment."""

from sorbonne.model import *
import numpy as np, cv2 as cv
from functools import lru_cache
from pathlib import Path

C = CAMERAS
cv.setNumThreads(1)
B0 = np.array(SCENE["board"])
OFF = "20261211-000622-game11-3524116"
ON = "20261211-002259-game6-3534716"
F = RESULT / "fit"


def img(p):
    a = cv.imread(str(p))
    if a is None:
        raise FileNotFoundError(p)
    return cv.cvtColor(a, cv.COLOR_BGR2RGB)


def put(p, a, q=93):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    assert cv.imwrite(
        str(p),
        np.ascontiguousarray(a[:, :, ::-1]),
        [cv.IMWRITE_JPEG_QUALITY, q] if p.suffix == ".jpg" else [],
    )


def real(k, folder=OFF):
    return img(
        ATLAS / "outputs/Four" / f"{k}-real.png"
        if folder == OFF
        else RESULT / "references" / folder / f"{k}.png"
    )


def project(k, B, pts, dist=True, T=None, r=None):
    if r is None:
        r = RIG[k]
    H = np.linalg.inv(r["T_reference"] if T is None else T) @ B
    p = np.asarray(pts)
    return cv.projectPoints(
        p.reshape(-1, 3).astype(float),
        cv.Rodrigues(H[:3, :3])[0],
        H[:3, 3],
        np.array(r["K"]),
        np.array(r["D"], float) if dist else None,
    )[0].reshape(p.shape[:-1] + (2,))


def rectify(a, k, B=B0, n=384, dist=True, T=None):
    y, x = np.mgrid[:n, :n].astype(float)
    xyz = np.dstack([0.4325 * ((x + 0.5) / n - 0.5), 0.420 * (0.5 - (y + 0.5) / n), 0 * x])
    m = project(k, B, xyz, dist, T).astype("f")
    return cv.remap(a, m, None, cv.INTER_LINEAR)


def cells(a, k, B=B0, dist=True, T=None, by=7, ret_pix=False):
    row, col, h, w = np.mgrid[0:8, 0:8, 0:by, 0:by]
    x = (col - 3.5) * 0.04423 + (w - (by - 1) / 2) * 0.018 / (by - 1)
    y = (row - 3.5) * 0.04454 + (h - (by - 1) / 2) * 0.018 / (by - 1)
    m = project(k, B, np.stack([x, y, x * 0], axis=-1), dist, T).astype("f")
    px = cv.remap(
        a, m.reshape(64, by * by, 2), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).reshape(8, 8, by, by, 3)
    return px if ret_pix else np.median(px, axis=(2, 3))


def montage(tiles, labels, dest, ncol=4, h=216, w=216):
    cells = []
    for im, l in zip(tiles, labels):
        a = cv.resize(im, (w, h), interpolation=cv.INTER_AREA if im.shape[1] >= w else cv.INTER_LINEAR)
        cv.putText(a, l, (3, 16), 0, 0.46, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(a, l, (3, 16), 0, 0.46, (255, 255, 255), 1, cv.LINE_AA)
        cells.append(a)
    while len(cells) % ncol:
        cells.append(cells[0] * 0)
    put(dest, np.vstack([np.hstack(cells[i : i + ncol]) for i in range(0, len(cells), ncol)]), 95)


if __name__ == "__main__":
    ls = [
        "real-off",
        "real-on",
        "iso100",
        "iso50",
        "iso32",
        "iso24",
        "iso16",
        "iso8",
        "dome0.0",
        "rough0.1",
        "rough0.45",
        "rough0.6",
        "lamp0off",
        "lamp1off",
        "key0",
        "key1",
        "key3",
        "key4",
        "key5",
        "led300000.0",
        "led1000000.0",
    ]
    for k in ("wrist", "shoulder_down"):
        tiles = []
        for tag in ls:
            photo = tag.startswith("real")
            a = (
                real(k, OFF if tag == "real-off" else ON)
                if photo
                else img(F / "iso" / tag / f"{k}.png")
            )
            tiles.append(rectify(a, k, n=268, dist=photo))
            if k == "wrist":
                g = cells(a, k, dist=photo)[2:6].mean(2)
                print(tag, g.mean().round(), g.std().round(), g.min().round(), g.max().round())
        montage(tiles, ls, F / (k + ".jpg"), 7, 177, 177)
    put(F / "veneer.jpg", cv.resize(img(USD / "textures/Veneer.png"), (416, 416)))
