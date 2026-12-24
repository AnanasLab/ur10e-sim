"""Evaluate the two clock assemblies on fixed physical windows, independent of shape version."""

from tools.masks import *
from tools.plate import *
import csv

D = RESULT / "dial-metrics"


def region(key, k):
    q = public(next(s for s in shots() if s[0] == key))
    body = q["specs"]["clock"]["pose"] @ mat([0, 0, -0.020])

    def box(a, b, c, origin):
        v = (
            np.asarray(
                [
                    [x * a * 0.5, y * b * 0.5, z * c * 0.5]
                    for x in (-1, 1)
                    for y in (-1, 1)
                    for z in (-1, 1)
                ]
            )
            + origin
        )
        x = project(k, body, v, T=q["cams"][k])
        mask = np.zeros(tuple(RIG[k]["size"][::-1]), np.uint8)
        cv.fillConvexPoly(mask, cv.convexHull(x.astype("i")), 1)
        return mask

    body_mask = box(0.148, 0.102, 0.056, [0.0, 0.0, 0.027])
    switch_mask = box(0.092, 0.028, 0.010, [0.0, 0.024, 0.046])
    return np.stack((body_mask, switch_mask))


def run(a, b):
    D.mkdir(exist_ok=True, parents=True)
    records = []
    groups = {}
    for mode in ("mj", "studio", "rtx-now", "cycles-preview"):
        for id in ALL:
            x = a / "results/paired/mujoco" / mode / id / "01.npz"
            y = b / "results/paired/mujoco" / mode / id / "01.npz"
            if not (x.exists() and y.exists()):
                continue
            with np.load(x) as before, np.load(y) as after:
                rr = case(id)
                for k in C:
                    m, u = region(id, k)
                    ref = img(SETS / id / (k + ".png"))
                    if m.sum() < 55:
                        continue
                    p = before[k]
                    q = after[k]

                    def dist(x, z):
                        return float(np.mean(cv.mean(cv.absdiff(x, ref), z)[:3]))

                    record = dict(
                        id=id,
                        split=rr["split"],
                        k=k,
                        pressed=rr["pressed"],
                        mode=mode,
                        px=int(m.sum()),
                        before=dist(p, m),
                        after=dist(q, m),
                        cap_before=dist(p, u),
                        cap_after=dist(q, u),
                    )
                    records.append(record)
                    if k == "wrist" and id in ("000622", "003656", "003656b", "234932"):
                        l, r = np.where(m)
                        t, s = slice(l.min() - 5, l.max() + 6), slice(r.min() - 5, r.max() + 6)
                        data = groups.setdefault((id, k), {})
                        data["Photo"] = ref[t, s]
                        data["old " + mode] = p[t, s]
                        data[mode] = q[t, s]
    for (id, k), g in groups.items():
        montage(list(g.values()), list(g), D / f"{k}-{id}.jpg", len(g), 211, 162)
    with (D / "pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    for mode in ("mj", "studio", "rtx-now", "cycles-preview"):
        for group in ("fit", "test", "extra"):
            rows = [p for p in records if p["mode"] == mode and p["split"] == group]
            if not rows:
                continue
            print(
                mode,
                group,
                len(rows),
                np.round(
                    [
                        np.mean([p[k] for p in rows])
                        for k in ("before", "after", "cap_before", "cap_after")
                    ],
                    3,
                ),
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
