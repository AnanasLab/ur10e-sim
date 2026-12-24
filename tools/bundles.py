"""Census of stand stills stored in acquisition ZIPs. Never unpack arbitrary paths."""

import hashlib, zipfile, re
from sorbonne.paths import *
import numpy as np, cv2 as cv

cv.setNumThreads(1)
D = ROOT / "review/photos"


def photos():
    src = Path.home() / "Videos/Sorbonne-Cameras"
    for f in sorted(src.iterdir()):
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as z:
                m = json.loads(z.read("frames.json"))
                for name in sorted(v for v in z.namelist() if v.endswith(".png")):
                    yield f, name, m[name], z.read(name)
        elif f.suffix.lower() in (".png", ".jpg", ".jpeg"):
            yield f, "", {}, f.read_bytes()


def run():
    D.mkdir(parents=True, exist_ok=True)
    data = []
    for j, (f, key, m, buf) in enumerate(photos()):
        a = cv.imdecode(np.frombuffer(buf, np.uint8), 1)
        if "size" in m:
            assert list(a.shape[1::-1]) == m["size"]
        sha = hashlib.sha256(buf).hexdigest()
        cam = re.search("cam[0-9]+", key or f.name)[0]
        record = dict(
            index=j,
            source=str(f),
            member=key,
            camera=cam,
            sha256=sha,
            received_unix_ns=m.get("received_unix_ns"),
            bytes=len(buf),
            resolution=list(a.shape[1::-1]),
            mean=a.mean((0, 1))[::-1].round(2).tolist(),
            high=round((a.min(2) > 240).mean(), 6),
        )
        data.append(record)
        if j % 60 == 0:
            sheet = np.zeros((100 * 10, 185 * 6, 3), np.uint8)
        x, y = j % 6 * 185, (j % 60 // 6) * 100
        tile = sheet[y : y + 99, x : x + 184]
        h, w = a.shape[:2]
        s = min(99 / h, 184 / w)
        b = cv.resize(a, (int(w * s), int(h * s)), interpolation=cv.INTER_AREA)
        tile[: len(b), : b.shape[1]] = b
        cv.rectangle(tile, (0, 0), (42, 12), (21, 24, 23), -1)
        cv.putText(
            tile,
            f"{j:03}:{cam[-1]}",
            (2, 10),
            cv.FONT_HERSHEY_SIMPLEX,
            0.36,
            (220, 245, 200),
            1,
            cv.LINE_AA,
        )
        if j % 60 == 59:
            cv.imwrite(str(D / f"z{j // 60}.jpg"), sheet, [1, 93])
    if len(data) % 60:
        cv.imwrite(str(D / f"z{j // 60}.jpg"), sheet, [1, 93])
    write(D / "bundles.json", data)
    print(len(data), len(set(r["sha256"] for r in data)), len(set(r["source"] for r in data)))


if __name__ == "__main__":
    run()
