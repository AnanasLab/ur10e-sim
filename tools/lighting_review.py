"""An offline, searchable audit of the LED decisions. Never inferred from the current renders."""

from sorbonne.paths import *
from PIL import Image
import numpy as np
from io import BytesIO
from functools import lru_cache
import csv, base64, os

D = ROOT / "review"
OUT = RESULT / "report"


def shrink(p, w=218, h=145):
    pic = Image.open(p) if isinstance(p, Path) else p.copy()
    pic.thumbnail((w, h), Image.Resampling.LANCZOS)
    f = BytesIO()
    pic.convert("RGB").save(f, format="WEBP", method=4, quality=74)
    return "data:image/webp;base64," + base64.b64encode(f.getvalue()).decode("ascii")


@lru_cache(None)
def sheet(i):
    return Image.open(D / "photos" / f"z{i}.jpg")


def build():
    rows = list(csv.DictReader((D / "ledger.csv").open(encoding="utf-8-sig")))
    index = read(D / "photos/bundles.json")
    photos = {v["sha256"]: v["index"] for v in index}
    assert [int(r["id"]) for r in rows] == list(range(len(rows)))
    groups = {}
    for l in rows:
        k = l["sha256"]
        assert all(
            l[x]
            for x in (
                "path",
                "server",
                "sha256",
                "camera",
                "type",
                "medium",
                "status",
                "LED",
                "confidence",
                "evidence",
                "interval",
            )
        )
        if k not in groups:
            groups[k] = len(groups)
        l["group"] = groups[k]
    audit = {}
    illustrations = {}
    for l in rows:
        key = l["group"]
        i = int(l["id"])
        d = ROOT / l["review_dir"]
        k = l["sha256"]
        if key in audit:
            assert l["LED"] == audit[key], i
            continue
        audit[key] = l["LED"]
        if not int(l["frames"] or 0) or l["type"] == "metadata":
            continue
        samples = []
        if l["medium"] == "video":
            if not (d / "frames.npy").is_file():
                raise RuntimeError(d)
            table = np.load(d / "frames.npy")
            assert len(table) == int(l["frames"]), d
            thumb = sorted((d / "thumbs").glob("*.jpg"))
            assert thumb, d
            lookup = {int(f.stem): f for f in thumb}
            stamps = np.asarray([table[id, 0] for id in lookup])
            if l["type"] == "simulation" and l["atlas"] == "False":
                continue
            if l["type"] == "simulation":
                requested = [float(np.median(stamps))]
            elif i == 47:
                requested = [1.0, 24.0, 47.0, 69.0, 98.0, 118.0, 140.0, 145.0]
            elif i == 48:
                requested = [3.125, 9.375, 15.625, 21.875, 27.125, 37.5]
            elif i == 907:
                requested = [3.0, 14.0, 27.0, 34.0, 40.3]
            elif i == 908:
                requested = [0.2, 32.0, 48.0, 61.0, 76.4]
            else:
                requested = np.linspace(stamps[0], stamps[-1], 3)
            for loc in sorted(set(int(np.argmin(abs(stamps - t))) for t in requested)):
                samples.append(
                    [
                        round(float(stamps[loc]), 3),
                        shrink(
                            thumb[loc],
                            310 if i in (47, 48, 907, 908) else 216,
                            210 if i in (47, 48, 907, 908) else 142,
                        ),
                    ]
                )
        elif k in photos:
            v = photos[k]
            x = v % 6 * 185
            y = (v % 60 // 6) * 100
            samples.append([None, shrink(sheet(v // 60).crop((x, y, x + 184, y + 99)), 126, 88)])
        elif (d / "image.jpg").is_file():
            samples.append([None, shrink(d / "image.jpg", 190, 137)])
        else:
            raise RuntimeError(str(d))
        illustrations[key] = samples
    print(len(rows), len(groups), len(illustrations), sum(map(len, illustrations.values())))
    fields = [key for key in rows[0]]
    blob = dict(fields=fields, records=[list(row.values()) for row in rows], images=illustrations)
    template = (ROOT / "viewer/review.html").read_text()
    assert template.count("/*EVIDENCE*/") == 1
    text = json.dumps(blob, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "LED.html").write_text(template.replace("/*EVIDENCE*/", text))
    print((OUT / "LED.html").stat().st_size)


if __name__ == "__main__":
    build()
