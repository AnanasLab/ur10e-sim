"""Verify every gallery asset, not just the first view of each sequence."""

from pathlib import Path
from collections import Counter
import sys
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
from sorbonne.paths import ROOT, RESULT, write


def verify_image(p):
    for camera in ("wrist", "shoulder_down", "left", "right"):
        stem = p.stem
        if stem.endswith("_s") or stem.endswith("_raw"):
            stem = stem.rsplit("_", 1)[0]
        if stem.endswith("_" + camera):
            break
    else:
        raise ValueError(p)
    size = {
        "wrist": (1280, 720),
        "shoulder_down": (1920, 1080),
        "left": (640, 480),
        "right": (640, 480),
    }[camera]
    group = p.parent.name
    if group.startswith("fold-"):
        assert camera == "shoulder_down", p
        size = (640, 480)
    small = p.stem.endswith("_s")
    if small:
        size = (512, round(512 * size[1] / size[0]))
    with Image.open(p) as im:
        assert im.format == "WEBP" and im.mode == "RGB", (p, im.mode)
        assert im.size == size, (p, size, im.size)
        im.load()
        mini = im.resize((16, 12))
        a, b = mini.convert("L").getextrema()
        assert b - a >= 10, (p, a, b)
    return p.stat().st_size


def check(public, workers):
    index = json.loads((public / "atlas.json").read_text())
    assert index["title"] == "Sorbonne" and len(index["sets"]) == 21 and len(index["perf"]) == 38
    for p in (public / "frames").glob("*.json"):
        assert json.loads(p.read_bytes()), p
    files = sorted((public / "im").rglob("*.webp"))
    assert files and all(not p.is_symlink() for p in files)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sizes = list(pool.map(verify_image, files, chunksize=25))
    c = Counter(
        "fold"
        if f.parent.name.startswith("fold-")
        else "motion"
        if f.parent.name.startswith("move-")
        else "native"
        if f.parent.name.startswith("native-")
        else "static"
        for f in files
    )
    print(c, sum(sizes), flush=True)
    assert c == dict(
        fold=246 * (2 + 20 * 3),
        motion=48 * (4 * (2 + 38 * 3) + 4),
        static=12 * 4 * (1 + 38 * 2) + 20,
        native=40,
    ), c
    return dict(
        sets=len(index["sets"]),
        modes=len(index["perf"]),
        images=len(files),
        groups=dict(c),
        total_bytes=sum(sizes),
        index_sha256=hashlib.sha256((public / "atlas.json").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    folder = ROOT / "viewer/public" if len(sys.argv) < 2 else Path(sys.argv[1])
    record = check(folder, 4)
    write(RESULT / "report/gallery-check.json", record)
