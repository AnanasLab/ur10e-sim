from sorbonne.paths import *
import cv2 as cv, numpy as np, collections

rev = ROOT / "review"
items = read(rev / "inventory.json")


def load(i, name):
    f = items[i]
    j = f["duplicate"] if f["duplicate"] is not None else i
    return rev / f"{j:04d}" / name


def tile(p, w, h):
    img = cv.imread(str(p)) if p.is_file() else None
    if img is None:
        return np.zeros((h, w, 3), np.uint8)
    return cv.resize(img, (w, h), interpolation=cv.INTER_AREA)


def label(im, t):
    cv.putText(im, t, (2, 14), 0, 0.41, (0, 0, 0), 3, cv.LINE_AA)
    cv.putText(im, t, (2, 14), 0, 0.41, (80, 240, 255), 1, cv.LINE_AA)
    return im


def make(name, seq, n, w, h):
    while len(seq) % n:
        seq.append(np.zeros((h, w, 3), np.uint8))
    cv.imwrite(
        str(rev / (name + ".jpg")),
        np.vstack([np.hstack(seq[j : j + n]) for j in range(0, len(seq), n)]),
        [1, 91],
    )


seq = []
for i in [*range(36, 40), *range(54, 160)]:
    if items[i]["duplicate"] != None and i >= 54:
        continue
    fr = sorted(load(i, "thumbs").glob("*.jpg"))
    if not fr:
        continue
    im = np.hstack([tile(fr[int((len(fr) - 1) * t)], 154, 94) for t in [0.10, 0.5, 0.98]])
    seq.append(label(im, f"{i} {Path(items[i]['path']).stem[:3]}"))
for i in range(0, len(seq), 39):
    make("vs" + str(i // 39), seq[i : i + 39], 3, 462, 94)
seq = []
for r in items:
    if r["media"] != "image" or r["duplicate"] != None:
        continue
    i = r["id"]
    seq.append(label(tile(load(i, "image.jpg"), 138, 84), str(i)))
for i in range(0, len(seq), 108):
    make("ph" + str(i // 108), seq[i : i + 108], 9, 138, 84)
from collections import defaultdict

groups = defaultdict(list)
for r in items:
    if r["id"] >= 519:
        groups[str(Path(r["path"]).parent)].append(r["id"])
for k, g in groups.items():
    print(min(g), max(g), k.split("/")[-1], Path(items[g[0]]["path"]).name)
print("meta")
for i, x in enumerate(items[:160]):
    d = read(load(i, "result.json"))
    if i < 49 and i not in range(35, 47):
        continue
    print(
        i,
        x["duplicate"],
        Path(x["path"]).parent.name,
        Path(x["path"]).stem,
        round(d.get("end", 0), 2),
        d.get("n"),
        d.get("audio_streams"),
    )
