from tools.masks import *
from sorbonne.surround import trim_triangles
import pickle
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

d = np.load(ART / "surround/gaussian.npz")
kd = cKDTree(d["xyz"])


def parts(tris):
    n = len(tris)
    _, b = np.unique((tris.reshape(-1, 3) * 2000).round().astype(int), axis=0, return_inverse=True)
    b = b.reshape(-1, 3)
    a = coo_matrix((np.ones(n * 3, "i"), (b.ravel(), np.roll(b, 1, axis=1).ravel())))
    ids = connected_components(a, directed=False)[1][b[:, 0]]
    return ids


def run():
    for item in pickle.load(open(ART / "surround/proxy.pkl", "rb")):
        t = trim_triangles(item, 0.082)["data"].reshape(-1, 3, 8)[:, :, :3]
        if len(t) == 0:
            continue
        X = t.mean(1)
        ids = parts(t)
        dist, idx = kd.query(X, k=3)
        dist = dist[:, -1] * 1000
        print(item["material"], len(t), len(set(ids)))
        for j in np.argsort(-np.bincount(ids))[:7]:
            if (ids == j).sum() < 32:
                continue
            u = X[ids == j]
            print(
                len(u),
                np.round(u.min(0), 2),
                np.round(u.max(0), 2),
                np.round(np.percentile(dist[ids == j], [25, 50, 80])).astype(int),
            )


def clean(record, threshold, margin=0.16):
    from sorbonne.surround import detached

    tris = record["data"].reshape(-1, 3, 8)
    unfiltered = tris[:, :, :3].mean(1)
    use = detached(unfiltered, 0.082)
    keep = np.ones(len(tris), bool)
    stats = []
    if use.sum():
        X = unfiltered[use]
        conn = parts(tris[use, :, :3])
        dist = kd.query(X, k=3)[0][:, -1]
        height = np.column_stack([1.044 - X[:, 0], 0.948 - X[:, 1], 0.847 + X[:, 2]])
        for i in np.unique(conn):
            idx = np.flatnonzero(conn == i)
            wall_gap = np.median(height[idx], axis=0)
            wall = int(wall_gap.argmin())
            missed = float(np.median(dist[idx]))
            # Expected-depth geometry supported only by splats close to a baked
            # wall or floor sometimes creates a second copy hovering in front.
            if wall_gap[wall] < margin and missed > threshold:
                keep[np.flatnonzero(use)[idx]] = False
                stats.append(
                    dict(
                        n=int(len(idx)),
                        plane=["east", "back", "floor"][wall],
                        distance=float(wall_gap[wall]),
                        p50_third_knn=missed,
                        bounds=[X[idx].min(axis=0).tolist(), X[idx].max(axis=0).tolist()],
                    )
                )
    return dict(record, data=tris[keep].reshape(-1, 8)), dict(
        original=len(tris), kept=int(keep.sum()), removed=stats
    )


HOME = RESULT / "fit/surfaces/support"


def save(thresh, margin=0.16, install=False):
    base = ART / "surround" / "proxy.pkl"
    backup = HOME / "source.pkl"
    import shutil

    HOME.mkdir(exist_ok=True, parents=True)
    if not backup.exists():
        shutil.copyfile(base, backup)
    with backup.open("rb") as f:
        raw = pickle.load(f)
    items = []
    summary = {}
    for item in raw:
        new, record = clean(item, thresh, margin)
        summary[item["material"]] = record
        items.append(new)
    tag = "p%03d-%03d" % (round(thresh * 1e3), round(margin * 1e3))
    write(HOME / (tag + ".json"), summary)
    print(tag, sum(r["original"] - r["kept"] for r in summary.values()), flush=True)
    if install:
        with base.with_suffix(".tmp").open("wb") as f:
            pickle.dump(items, f, protocol=5)
        base.with_suffix(".tmp").replace(base)
        write(ART / "surround/support.json", dict(threshold=thresh, margin=margin, summary=summary))
    return tag, items


def test():
    from tools.surfaces import Regions
    from sorbonne import native, gl
    from sorbonne.visual import room_meshes

    base = list(room_meshes())
    out = []
    for mode in ("mj", "fast"):
        tests = [Regions(mode, i) for i in [False, True]]
        for cut, gap in [
            (9.0, 0.16),
            (0.080, 0.16),
            (0.062, 0.16),
            (0.046, 0.16),
            (0.056, 0.2),
            (0.038, 0.23),
        ]:
            tag, meshes = save(cut, gap)
            for item, prior in zip(meshes, base):
                item["tex"] = prior["tex"]
            native.room_meshes = gl.room_meshes = lambda: iter(meshes)
            for r in tests:
                cfg = Config(engine="mujoco", chess=True, quality=mode, led=r.led)
                vis = (native.Native if mode == "mj" else gl.Raster)(cfg, mode, cfg.led)
                try:
                    q = r.q
                    vis.reset(q["specs"])
                    x, _ = vis.capture(q["links"], q["cams"], q["specs"])
                    z = r.score(x, HOME / mode / tag / ("on" if r.led else "off"))
                    out.append(dict(mode=mode, threshold=cut, margin=gap, tag=tag, led=r.led, **z))
                    print(
                        mode,
                        tag,
                        r.led,
                        np.round(
                            [z["avg"][k] for k in ("room", "base", "walls", "noise")]
                            + [z["rows"][k]["room"] for k in ("right", "left")],
                            3,
                        ),
                    )
                    write(HOME / "trials.json", plain(out))
                finally:
                    vis.close()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    elif sys.argv[1] == "test":
        test()
    else:
        save(float(sys.argv[1]), float(sys.argv[2]), True)


def choose():
    rows = read(HOME / "trials.json")
    assert len(rows) == 24
    by = {}
    for x in rows:
        v = by.setdefault(x["tag"], [])
        v.append(x["avg"]["room"] + 0.50 * x["avg"]["noise"] + 0.15 * x["avg"]["base"])
    d = {k: float(np.mean(z)) for k, z in by.items()}
    ranked = sorted(d, key=d.get)
    key = ranked[0]
    best = next(x for x in rows if x["tag"] == key)
    write(HOME / "ranking.json", dict(order=ranked, loss=d))
    print(d, key)
    save(best["threshold"], best["margin"], True)
