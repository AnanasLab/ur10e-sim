"""Evaluate the two visible strands, including terminal clearance on recorded poses."""

from tools.anchors import *
from sorbonne.harness import curves, ROOT
from functools import lru_cache


def reprojection(pts, par):
    values = {}
    for i in [8, 11, 15]:
        for k, trace in marks[i].items():
            P = getP(k, i, parent=par, bias=phase(k))
            rgb = img(RESULT / "motion" / "002259" / "real" / f"{i:02d}" / (k + ".png"))[
                : 550 if k == "shoulder_down" else 300
            ].copy()
            estimate = proj(k, P, pts.mean(0))
            err = cKDTree(path(estimate, 1001)).query(path(trace))[0]
            values[k + "_" + str(i)] = np.percentile(err, [50, 90, 100])
            for line in pts:
                uv = proj(k, P, line)
                cv.polylines(
                    rgb,
                    [np.int32(uv.round())],
                    False,
                    (12, 225, 182),
                    1 if k == "right" else 3,
                    cv.LINE_AA,
                )
            if k == "shoulder_down":
                rgb = rgb[:, 720:1340]
            put(D / "audit" / f"{i}-{k}.jpg", rgb)
    return values


def inside(r, points):
    # Test ray parity on each closed component separately. Test the set union.
    tri = r["data"][:, :3].astype(float).reshape(-1, 3, 3)
    v = tri[:, 0]
    e = tri[:, 1] - v
    f = tri[:, 2] - v
    dir = np.array([0.182617, -0.393995, 0.87])
    h = np.cross(dir, f)
    det = np.sum(h * e, 1)
    w = abs(det) > 1e-14
    scale = 1.0 / det[w]
    result = []
    v, e, f, h = [x[w] for x in (v, e, f, h)]
    for p in points:
        l = p - v
        u = np.sum(h * l, axis=1) * scale
        q = np.cross(l, e)
        j = np.sum(q * dir, axis=1) * scale
        t = np.sum(f * q, axis=1) * scale
        result.append(bool(((t >= 0) & (u >= 0) & (j >= 0) & (u + j <= 1)).sum() % 2))
    return np.array(result)


def evaluate():
    params = read(ROOT / "configs/harness.json")
    pts = curves(params)
    par = params["owner"]
    measures = reprojection(pts, par)
    print("error", {k: np.round(d, 1).tolist() for k, d in measures.items()})
    records0 = [
        v
        for v in records(Config(), {})
        if v["owner"] in ("forearm_link", par, "wrist_1_link") and v["material"] != "Harness"
    ]
    lengths = 1.0e3 * np.linalg.norm(np.diff(pts, axis=1), axis=2).sum(1)
    nodes = np.concatenate([pts[:, 0, :], pts[:, -1, :]])
    groups1 = dict(groups())
    a = [s for m in groups1.values() for s in m]
    n = len(a)
    out = {}
    for k, j in [(par, 0), ("forearm_link", 2), ("wrist_1_link", 2)]:
        ts = np.array([np.linalg.inv(x[k]) @ x[par] for x in a])
        p = ts[:, :3, :3] @ nodes[j : j + 2].T + ts[:, :3, 3:4]
        idx, pid = np.unique(
            np.round(p.transpose(0, 2, 1).reshape(-1, 3), 6), axis=0, return_inverse=True
        )
        mask = np.zeros(len(idx), bool)
        for r in records0:
            if k == r["owner"]:
                mask |= inside(r, idx)
        hit = mask[pid].reshape(n, 2)
        out[k] = hit
        print(k, n, len(idx), hit.sum(0), np.round((idx[~mask] * 1000)[:2], 1), flush=True)
    total = out[par] & (out["forearm_link"] | out["wrist_1_link"])
    write(
        D / "audit/metrics.json",
        plain(
            dict(
                fit=measures,
                count=n,
                groups={k: len(v) for k, v in groups1.items()},
                length_mm=lengths,
                ok=total.sum(0),
                terminals=out,
            )
        ),
    )
    print("covered", total.sum(0), lengths)


if __name__ == "__main__":
    evaluate()
