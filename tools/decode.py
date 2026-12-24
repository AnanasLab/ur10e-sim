"""Audit all source frames. Save small time-addressable derivatives on the server."""

from sorbonne.paths import *
import av, cv2 as cv, numpy as np, hashlib, csv, sys, io, os, traceback
from concurrent.futures import ProcessPoolExecutor

P = Path
out = ROOT / "review"
cv.setNumThreads(1)


def sha(f):
    return hashlib.file_digest(f.open("rb"), "sha256").hexdigest()


files = read(ROOT / "source-map.json")


def inventory():
    regs = [
        (v["host"], v["path"])
        for v in csv.DictReader(open(ATLAS / "outputs/SceneAtlas/videos.csv", encoding="utf-8-sig"))
    ]
    server = {p for h, p in regs if h != "Mac"}
    photos = [("Mac", k) for k, v in files.items() if v["kind"] == "photo"]
    for f in [P.home() / "chess-recordings", P.home() / "Videos/Sorbonne-Cameras", SRC / "video"]:
        for p in sorted(f.rglob("*")):
            if not p.is_file():
                continue
            k = str(p).replace(str(SRC / "video/") + "/", "/tmp/")
            if p.suffix.lower() in [".mp4", ".avi", ".mov", ".webm", ".mkv"] and k not in server:
                regs.append(("robot-lab", k))
            elif p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"] and "Sorbonne-Cameras" not in k:
                photos.append(("robot-lab", k))
    regs.extend(
        [("Mac", p) for p, v in files.items() if v["kind"] == "video" and ("Mac", p) not in regs]
    )
    bad = []
    for p, s in files.items():
        d = P(s["dest"])
        if not d.exists() or sha(d) != s["sha"]:
            bad.append(p)
    write(out / "mismatches.json", bad)
    rows = []
    seen = {}
    extra = [("Mac", k) for k, v in files.items() if v["kind"].startswith("extra-")]
    for i, (h, p) in enumerate(regs + photos + extra):
        media = "image" if i >= len(regs) else "video"
        if i >= len(regs) + len(photos):
            media = "video" if files[p]["kind"] == "extra-video" else "image"
        f = P(files[p]["dest"]) if h == "Mac" else P(p.replace("/tmp/", str(SRC / "video") + "/"))
        if f.exists() and p not in bad:
            digest = sha(f)
            dupe = seen.get(digest)
            seen.setdefault(digest, i)
        else:
            digest = dupe = None
        rows.append(
            dict(id=i, path=p, host=h, media=media, sha=digest, duplicate=dupe, server=str(f.resolve()))
        )
    index = out / "inventory.json"
    if index.exists():
        previous = read(index)
        old_order = [(q["host"], q["path"], q["media"]) for q in previous]
        by_key = {(q["host"], q["path"], q["media"]): q for q in rows}
        if len(by_key) != len(rows) or not set(old_order).issubset(by_key):
            write(out / "rescan.json", rows)
            raise RuntimeError(
                "Source paths removed, renamed or duplicated. Compare inventory.json with rescan.json."
            )
        rows = [by_key.pop(k) for k in old_order] + list(by_key.values())
        seen = {}
        for i, q in enumerate(rows):
            q["id"] = i
            q["duplicate"] = seen.get(q["sha"]) if q["sha"] else None
            if q["sha"]:
                seen.setdefault(q["sha"], i)
        if any(q["sha"] != r["sha"] for q, r in zip(previous, rows)):
            write(out / "rescan.json", rows)
            raise RuntimeError(
                "Source hashes changed. Review rescan.json before replacing derivatives."
            )
    write(index, rows)
    print(
        "Inventory",
        len(regs),
        "videos",
        len(photos),
        "photos",
        len(seen),
        "unique",
        len(bad),
        "mismatches",
        bad[:4],
    )
    return rows


def audit(row):
    i, f = row["id"], row["server"]
    d = out / f"{i:04d}"
    d.mkdir(exist_ok=True)
    if (
        (d / "result.json").exists()
        and read(d / "result.json").get("sha") == row["sha"]
        and read(d / "result.json").get("ok")
    ):
        return
    try:
        if row["media"] == "image":
            im = cv.imread(f)
            assert im is not None
            sz = im.shape
            scale = min(1.0, 420 / sz[1], 280 / sz[0])
            small = cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            cv.imwrite(str(d / "image.jpg"), small, [1, 90])
            res = dict(n=1, size=list(sz), ok=True)
        else:
            c = av.open(f)
            s = c.streams.video[0]
            s.thread_count = 2
            fps = float(s.average_rate or s.guessed_rate or 1)
            n0 = s.frames
            duration = float(s.duration * s.time_base) if s.duration else (c.duration or 0) / 1e6
            na = len(c.streams.audio)
            n = 0
            table = []
            w, h = s.width, s.height
            times = np.linspace(0, max(0, duration - 1 / fps), 9)
            images = []
            last = None
            rendir = d / "thumbs"
            rendir.mkdir(exist_ok=True)
            nxt = 0
            rot = 0
            for frame in c.decode(s):
                t = float(frame.time if frame.time is not None else n / fps)
                if n == 0:
                    t0 = t
                    rot = frame.rotation
                w0 = min(384, w)
                h0 = round(w0 * h / w / 2) * 2
                im = frame.reformat(
                    width=w0, height=h0, format="bgr24", interpolation="AREA"
                ).to_ndarray()
                if rot:
                    im = np.ascontiguousarray(np.rot90(im, round(rot / 90)))
                gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
                col = cv.mean(im)
                table.append(
                    [
                        t,
                        *col[:3],
                        gray.std(),
                        (gray >= 246).mean(),
                        (gray >= 225).mean(),
                        (gray <= 6).mean(),
                        np.abs(np.diff(gray.astype("f"), axis=0)).mean(),
                        0 if last is None else cv.mean(cv.absdiff(gray, last))[0],
                    ]
                )
                last = gray
                if t - t0 >= nxt:
                    cv.imwrite(str(rendir / f"{n:07d}.jpg"), im, [1, 89])
                    nxt += max(0.25, duration / 300)
                if len(images) < len(times) and t - t0 >= times[len(images)] - 1 / (2 * fps):
                    images.append((n, t, im))
                n += 1
            if not n:
                raise ValueError("zero decoded frames")
            if images[-1][0] != n - 1:
                images = images[:8] + [(n - 1, t, im)]
            cv.imwrite(str(rendir / f"{n - 1:07d}.jpg"), im, [1, 90])
            cells = []
            for j, tt, img in images:
                cell = cv.resize(img, (224, 126), interpolation=cv.INTER_AREA)
                cv.putText(cell, "%d %.2fs" % (i, tt), (4, 120), 0, 0.39, (0, 0, 0), 3, cv.LINE_AA)
                cv.putText(
                    cell, "%d %.2fs" % (i, tt), (4, 120), 0, 0.39, (255, 255, 255), 1, cv.LINE_AA
                )
                cells.append(cell)
            while len(cells) % 3:
                cells.append(np.zeros_like(cells[0]))
            cv.imwrite(
                str(d / "range.jpg"),
                np.vstack([np.hstack(cells[i : i + 3]) for i in range(0, len(cells), 3)]),
                [1, 91],
            )
            a = np.array(table)
            np.save(d / "frames.npy", a)
            res = dict(
                n=n,
                expected=n0,
                declared_s=duration,
                fps=fps,
                size=[w, h],
                rotation=rot,
                audio_streams=na,
                pts_start=t0,
                pts_last=t,
                end=t + 1 / fps,
                ts=[q[1] for q in images],
                avg=[float(x) for x in a.mean(0)],
                peak_change_t=float(a[a[:, 9].argmax(), 0]),
                ok=n > 0 and (n0 == 0 or n0 == n),
            )
            c.close()
        write(d / "result.json", dict(res, sha=row["sha"]))
        if not res["ok"]:
            print(i, res)
    except Exception as e:
        print(i, repr(e))
        write(d / "result.json", dict(ok=False, error=repr(e), sha=row["sha"]))


if __name__ == "__main__":
    rows = inventory()
    items = [x for x in rows if x["sha"] and x["duplicate"] is None]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(audit, items)):
            if i % 50 == 0:
                print("done", i)
    print("complete")
