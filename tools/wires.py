"""Recover the visible service loop from 002259. Only geometric registration, no pixel texture."""

from tools.riglab import *
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

# Approximate centre line of the two strands. Coordinates on decoded training frames.
marks = {
    8: dict(
        right=[
            [257, 12],
            [247, 18],
            [238, 29],
            [226, 47],
            [214, 61],
            [204, 68],
            [191, 73],
            [178, 72],
            [166, 68],
            [153, 60],
            [142, 48],
            [134, 36],
            [126, 18],
            [120, 0],
        ],
        shoulder_down=[
            [970, 0],
            [956, 93],
            [960, 168],
            [980, 231],
            [1018, 297],
            [1064, 336],
            [1126, 370],
            [1171, 361],
            [1213, 332],
            [1241, 278],
            [1254, 220],
            [1244, 147],
            [1222, 62],
            [1200, 0],
        ],
    ),
    11: dict(
        right=[
            [254, 58],
            [243, 64],
            [232, 76],
            [220, 90],
            [206, 102],
            [191, 108],
            [177, 108],
            [164, 105],
            [151, 96],
            [141, 86],
            [133, 74],
            [126, 56],
            [120, 37],
            [115, 16],
            [111, 0],
        ],
        shoulder_down=[
            [961, 102],
            [972, 151],
            [969, 223],
            [964, 301],
            [975, 370],
            [998, 432],
            [1039, 481],
            [1081, 511],
            [1134, 529],
            [1170, 517],
            [1197, 483],
            [1211, 444],
            [1214, 395],
            [1209, 325],
            [1193, 246],
            [1167, 157],
            [1138, 97],
            [1109, 45],
            [1088, 13],
        ],
    ),
    15: dict(
        right=[
            [252, 101],
            [238, 107],
            [224, 118],
            [213, 131],
            [197, 138],
            [182, 141],
            [167, 139],
            [151, 131],
            [138, 116],
            [128, 93],
            [123, 72],
            [114, 37],
            [102, 2],
        ],
        shoulder_down=[[964, 358], [960, 405], [959, 471], [965, 549]],
    ),
}


def path(x, n=101):
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    return CubicSpline(t / t[-1], x)(np.linspace(0, 1, n))


def transform(k, l, c, parent="tool0"):
    return np.linalg.inv(c[k]) @ l[parent]


@lru_cache(None)
def poses(tag):
    a = read(RESULT / "motion" / tag / "sequence.json")["rows"]
    q = CubicSpline(np.arange(len(a)), np.array([t["q"] for t in a]), axis=0)
    return a, q


def pose(k, i, tag="002259", bias=0.0):
    a, q = poses(tag)
    dt = a[i]["shots"][k]["error_ms"]
    l = last(fk(q(i + 0.015 * (dt + bias)), a[i]["pre"]))
    c = cameras(l)
    return l, c


def getP(k, i, tag="002259", parent="tool0", bias=0.0):
    l, c = pose(k, i, tag, bias)
    return transform(k, l, c, parent)


def proj(k, t, x):
    return project(k, t, x, T=I)


def undistort(k, x):
    return cv.undistortPoints(
        np.array(x, float).reshape(-1, 1, 2), np.array(RIG[k]["K"]), np.array(RIG[k]["D"])
    ).reshape(-1, 2)


def tri(i, count=15):
    K = "right"
    J = "shoulder_down"
    t = getP(K, i)
    s = getP(J, i)
    a = path(marks[i][K], count)
    b = path(marks[i][J], 501)
    u = undistort(K, a)
    v = undistort(J, b)
    # Backproject each right-camera point onto the trace in the second view.
    r = []
    for j, w in enumerate(u):
        z = cv.triangulatePoints(t[:3], s[:3], np.tile(w, (len(b), 1)).T, v.T)
        xyz = (z[:3] / z[3:]).T
        cost = np.linalg.norm(proj(K, t, xyz) - a[j], axis=1) + 0.33 * np.linalg.norm(
            proj(J, s, xyz) - b, axis=1
        )
        m = np.argmin(cost + 26.0 * (np.linspace(0, 1, len(v)) - j / (count - 1)) ** 2)
        r.append(xyz[m])
        print(j, np.round(a[j]), np.round(b[m]), np.round(xyz[m] * 1000), round(cost[m], 2))
    print("length", np.linalg.norm(np.diff(r, axis=0), axis=1).sum())
    return np.array(r)


if __name__ == "__main__":
    tri(11, 14)


seed = np.array(
    [
        [39.0, 13.0, -46.0],
        [48.0, 56.0, -18.0],
        [42.0, 98.0, 21.0],
        [51.0, 146.0, 48.0],
        [68.0, 190.0, 54.0],
        [105.0, 211.0, 43.0],
        [124.0, 209.0, -5.0],
        [111.0, 233.0, -51.0],
        [93.0, 248.0, -91.0],
        [76.0, 265.0, -136.0],
    ]
)


def phase(k):
    if k not in ("left", "right"):
        return 0.0
    return read(RESULT / "side-phase" / "002259" / (k + ".json"))["summary"]["offset_ms"]


def fit(parent):
    from time import perf_counter

    n = len(seed)
    tt = np.linspace(0, 1, n)
    w = CubicSpline(tt, np.eye(n))(np.linspace(0, 1, 141))
    PP = []
    traces = []
    norms = []
    l, c = pose("shoulder_down", 11)
    basis = np.linalg.inv(l[parent]) @ l["tool0"]
    for i in [8, 11]:
        for k in ["right", "shoulder_down"]:
            PP.append(getP(k, i, parent=parent, bias=phase(k)) @ basis)
            traces.append(path(marks[i][k], 91))
            norms.append(1.0 if k == "right" else 0.27)
    trees = [cKDTree(a) for a in traces]

    def loss(q):
        nodes = q.reshape(-1, 3)
        v = w @ nodes
        res = []
        for j, (P, a, s, tree) in enumerate(zip(PP, traces, norms, trees)):
            name = ["right", "shoulder_down"][j % 2]
            b = proj(name, P, v * 0.001)
            # Ignore only the invisible ends of a partially clipped trace.
            d = cKDTree(b).query(a)[0]
            m = tree.query(b)[0]
            crop = np.maximum(b[:, 1] * (-1), 0)
            m = np.maximum(0.0, m - crop)
            if j == 3:
                m[:10] = 0
            res.extend([d * s, m[::2] * s])
        lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
        res.extend(
            [
                (nodes - seed).ravel() * 0.26,
                (nodes[0] - seed[0]) * 1.15,
                (nodes[-1] - seed[-1]) * 0.68,
                np.diff(nodes, axis=0, n=2).ravel() * 0.6,
                (lengths - np.mean(lengths)) * 0.48,
            ]
        )
        return np.hstack(res)

    start = perf_counter()
    res = least_squares(loss, seed.ravel(), max_nfev=70, ftol=1.0e-6, loss="linear")
    nodes = res.x.reshape(-1, 3)
    v = path(nodes * 0.001, 601)
    records = {}
    d = D / "compensated" / parent
    for i in [8, 11, 15]:
        for k in marks[i]:
            a = path(marks[i][k], 91)
            b = proj(k, getP(k, i, parent=parent, bias=phase(k)) @ basis, v)
            err = cKDTree(b).query(a)[0]
            records[k + str(i)] = np.percentile(err, [50, 90, 100])
            color = [10, 215, 221]
            image = img(D / f"{i}-{k}.jpg")
            cv.polylines(image, [b.round().astype("i")], False, color, 2, cv.LINE_AA)
            put(d / f"{i}-{k}.jpg", image)
    length = np.linalg.norm(np.diff(v, axis=0), axis=1).sum()
    print(
        parent,
        round(perf_counter() - start, 2),
        round(length, 3),
        round(res.cost, 3),
        np.round(list(records.values()), 2).tolist(),
        flush=True,
    )
    state = plain(
        dict(parent=parent, basis=basis, mm=nodes, length=length, error=records, cost=res.cost)
    )
    write(d / "info.json", state)
    return state


if __name__ == "__main__" and "fit" in sys.argv:
    for key in ("tool0", "wrist_2_link", "wrist_1_link", "forearm_link"):
        fit(key)
