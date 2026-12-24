"""Reconcile the archived camera-renders with actual acquisitions, including both side conventions."""

from tools.capture import Game
from tools.plate import *
import hashlib


def run():
    base = CHESS.parent / "chess-design/camera-renders"
    meta = read(base / "real-source.json")
    g = Game("004215")
    pairs = {}
    for k in ("wrist", "shoulder_down", "left", "right"):
        fn = base / ("real-" + k + ".png")
        a = img(fn)
        n = meta["views"][k]["frame"]
        variants = []
        for tag in ("left", "right") if k in ("left", "right") else [k]:
            b = g.frames(tag, [n])[n]
            for rev, v in ((False, b), (True, b[::-1, ::-1])):
                e = cv.absdiff(a, v)
                variants.append(
                    dict(view=tag, rotated=rev, n=n, mean=e.mean().item(), peak=e.max().item())
                )
        variants.sort(key=lambda t: t["mean"])
        pairs[k] = dict(sha=hashlib.sha256(fn.read_bytes()).hexdigest(), tests=variants)
        print(k, variants[0])
    write(ROOT / "review/photos/conventions.json", pairs)
    assert max(r["tests"][0]["mean"] for r in pairs.values()) < 4


def classify_camera_still(j):
    # No per-frame lamp claims for an off-camera view or a close-up.
    if j in (2, 4, 7, 9, 15, 17, 97, 355):
        return (
            "unknown",
            "none",
            "В кадре видны стена, помещение или манипулятор. Источник света вне поля.",
        )
    if j < 96:
        return (
            "off",
            "medium",
            "Калибровка. В серии видны рассеянные или прямоугольные отражения, нет светящихся стоек и узкой ломаной полосы. Шахмат нет.",
        )
    if j in (98, 99, 102, 103, 104, 105, 352):
        return (
            "off",
            "medium",
            "Обзор меток с боковой стороны. На вертикалях нет прямой яркой линии. Шахмат нет.",
        )
    return (
        "unknown",
        "low",
        "Калибровочные метки. Область возможного блика видна частично, прямой ракурс на полосу отсутствует. Шахмат нет.",
    )


def merge_census(out, root):
    f = root / "photos" / "bundles.json"
    if not f.exists():
        return
    hashes = {x["sha256"]: x["id"] for x in out}
    for q in read(f):
        j = q["index"]
        source = q["source"]
        tag = source + ("::" + q["member"] if q["member"] else "")
        led, conf, note = classify_camera_still(j)
        row = dict.fromkeys(out[0], "")
        row.update(
            id=len(out),
            atlas=False,
            host="robot-lab",
            path=tag,
            server=source,
            sha256=q["sha256"],
            same_sha_id=hashes.get(q["sha256"]),
            camera=q["camera"],
            type="calibration photo",
            medium="image",
            status="ok",
            frames=1,
            coverage_pts="image",
            LED=led,
            confidence=conf,
            check_pts_s=("%d ns unix" % q["received_unix_ns"])
            if q["received_unix_ns"]
            else Path(tag).stem,
            evidence=note + f" Лист z{j // 60}.jpg, №{j}.",
            review_dir="review/photos",
            interval="single",
        )
        out.append(row)
        hashes.setdefault(q["sha256"], row["id"])


if __name__ == "__main__":
    run()
