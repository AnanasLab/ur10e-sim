"""Constant hardware or a reflected ceiling rectangle? Track the two projected hypotheses."""

from tools.mirror_rays import *
from sorbonne.cycles import plain
import sys


def verify(which):
    d = RESULT / "motion" / which
    target = RESULT / "fit" / "anchors"
    target.mkdir(parents=True, exist_ok=True)
    k = "wrist"
    uv = np.array([[621.0, 106.0], [766.0, 112.0], [764.0, 129.0], [621.0, 125.0]])
    origin, direction = ray(k, uv)
    n = table_pose()[:3, 2]
    base = np.array(TABLE["center"])
    xyz = origin + direction * ((2.18 - origin[:, 2]) / direction[:, 2])[:, None]
    reflected = xyz - 2 * ((xyz - base) @ n)[:, None] * n
    original = read(d / "sequence.json")["rows"]
    rows = []
    tiles = []
    titles = []
    for r in original:
        j = r["i"]
        A = img(d / "real" / ("%02d" % j) / (k + ".png"))
        T = cameras(last(fk(r["q"], r["pre"])))[k]
        metal = project(k, I, origin, T=T)
        lamp = project(k, I, reflected, T=T)
        center = (metal.mean(0) + lamp.mean(0)) / 2
        x, y = np.int32(np.clip(center - [169, 81], [0, 0], [A.shape[1] - 338, A.shape[0] - 162]))
        crop = A[y : y + 162, x : x + 338].copy()
        candidates = []
        v = cv.morphologyEx((crop.min(2) > 201).astype("u1"), cv.MORPH_CLOSE, np.ones((4, 9), "u1"))
        contours = cv.findContours(v, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            rr = cv.minAreaRect(c)
            w, h = sorted(rr[1], reverse=True)
            if cv.contourArea(c) < 420 or w < 60 or h < 6 or w / h < 2:
                continue
            u = np.array(rr[0]) + [x, y]
            candidates.append(
                dict(
                    reference=u,
                    rect=rr,
                    metal=np.linalg.norm(u - metal.mean(0)),
                    lamp=np.linalg.norm(u - lamp.mean(0)),
                )
            )
        for i, col in zip([metal, lamp], [(20, 210, 210), (255, 95, 60)]):
            cv.polylines(crop, [np.int32(i - [x, y])], True, col, 1, cv.LINE_AA)
        tiles.append(crop)
        titles.append("%02d" % j)
        rows.append(dict(index=j, metal=metal, lamp=lamp, candidates=candidates))
    montage(tiles, titles, target / (which + ".jpg"), 4, 162, 338)
    write(target / (which + ".json"), plain(dict(input=uv, plane_z=2.18, luminaire=xyz, rows=rows)))
    for r in rows[::3]:
        print(
            which,
            r["index"],
            r["metal"].mean(0).round(),
            r["lamp"].mean(0).round(),
            [(int(b["lamp"]), int(b["metal"])) for b in r["candidates"]],
        )


if __name__ == "__main__":
    for group in sys.argv[1:] or ["002259"]:
        verify(group)
