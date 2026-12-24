"""Compact native review strip. Frame map points back to the full originals."""

import numpy as np, cv2 as cv, csv, subprocess
from sorbonne.paths import *

base = ROOT / "review"
items = read(base / "inventory.json")


def load(i):
    j = items[i]["duplicate"] if items[i]["duplicate"] is not None else i
    return (base / "salvage" if j in (152, 153) else base) / f"{j:04d}"


W, H = 224, 136


def cell(i, z):
    root = load(i)
    f = z[1]
    m = cv.imread(str(root / "thumbs" / f"{f:07d}.jpg"))
    a = cv.resize(m, (W, H), interpolation=cv.INTER_AREA)
    t = f"{i}  {z[0]:.2f}s"
    cv.putText(a, t, (2, H - 6), 0, 0.41, (0, 0, 0), 3, cv.LINE_AA)
    cv.putText(a, t, (2, H - 6), 0, 0.41, (255, 255, 255), 1, cv.LINE_AA)
    return a


def ts(i):
    d = load(i)
    pt = np.load(d / "frames.npy")[:, 0]
    return np.array([[pt[int(f.stem)], int(f.stem)] for f in sorted((d / "thumbs").glob("*.jpg"))])


groups = (
    [[k + 4, k + 2, k, k + 1, k + 3] for k in (58, 66, 74, 82, 90, 98, 106, 114, 122, 130, 135)]
    + [[i, i + 1] for i in [140, 146, 148, 150, 152, 154]]
    + [[54]]
)
frames = base / "proxy"
frames.mkdir(exist_ok=True)
j = 0
rows = []
for g in groups:
    streams = [ts(i) for i in g]
    N = max(6, min(320, max(map(len, streams))))
    start = j
    for f in range(N):
        a = []
        for i, s in zip(g, streams):
            row = s[round((len(s) - 1) * f / (N - 1))]
            a.append(cell(i, (row[0], int(row[1]))))
            rows.append([j, j / 8, i, int(row[1]), row[0]])
        while len(a) < 6:
            a.append(np.zeros_like(a[0]))
        name = Path(items[g[0]]["path"]).parent.name
        cv.putText(a[5], name[:18], (4, 38), 0, 0.5, (170, 231, 247), 1, cv.LINE_AA)
        cv.putText(a[5], str(g), (4, 78), 0, 0.43, (210, 225, 230), 1, cv.LINE_AA)
        if g[0] == 152:
            cv.putText(a[5], "~7 fps, PTS lost", (4, 108), 0, 0.49, (122, 181, 255), 1, cv.LINE_AA)
        tile = np.vstack([np.hstack(a[:3]), np.hstack(a[3:])])
        cv.imwrite(str(frames / f"{j:05d}.jpg"), tile, [1, 89])
        j += 1
    print(name, g, start, j, start / 8, j / 8)
with (base / "proxy.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["frame", "time", "source_id", "source_frame", "pts"])
    w.writerows(rows)
subprocess.run(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        "8",
        "-i",
        str(frames / "%05d.jpg"),
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "22",
        "-movflags",
        "+faststart",
        str(base / "multicam.mp4"),
    ],
    check=True,
)
print("size", (base / "multicam.mp4").stat().st_size)
