"""Light geometry triangulated from table reflection supports, in UR Base."""

from tools.grade import *
from tools.lighting import reflected_led
from sorbonne.light import light
from sorbonne.visual import *


def ray(k, uv):
    r = RIG[k]
    T = np.array(r["T_reference"])
    v = cv.undistortPoints(np.array(uv, float).reshape(-1, 1, 2), np.array(r["K"]), np.array(r["D"]))[
        :, 0
    ]
    A = T[:3, 3]
    d = np.column_stack([v, np.ones(len(v))]) @ T[:3, :3].T
    n = np.array(TABLE["Q"])[:, 2]
    p = np.array(TABLE["center"])
    ix = (p - A) @ n / (d @ n)
    start = A + ix[:, None] * d
    bounce = d - 2.0 * (d @ n)[:, None] * n
    return start, bounce


def hit_at_z(k, uv, z):
    a, d = ray(k, uv)
    return a + d * ((z - a[:, 2]) / d[:, 2])[:, None]


def outlines(k, roi):
    x, y, u, v = roi
    a = real(k)
    val = a[y:v, x:u].min(2)
    shapes = cv.findContours((val > 184).astype("u1"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    z = []
    for s in shapes:
        if cv.contourArea(s) < 90:
            continue
        poly = cv.approxPolyDP(s, 2.4, True)[:, 0] + [x, y]
        z.append(poly)
    return z


def occlusions(k, pt):
    import trimesh

    a, d = ray(k, pt)
    d /= np.linalg.norm(d, axis=1)[:, None]
    cfg = Config(chess=True)
    xyz = []
    parts = []
    key = []
    state = objects(cfg, {})
    poses = {**last(fk(Q0, 0)), **{k: v["pose"] for k, v in state.items()}, "": I}
    for r in records(cfg, state):
        p = r["data"][:, :3].astype(float)
        T = poses[r["owner"]]
        xyz.append(p @ T[:3, :3].T + T[:3, 3])
        key.append(r["path"].split("/")[-1])
        parts.extend([len(key) - 1] * (len(p) // 3))
    v = np.concatenate(xyz, axis=0)
    m = trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=False)
    P, Q, R = m.triangles.transpose(1, 0, 2)
    e1 = Q - P
    e2 = R - P
    result = []
    dot = lambda a, b: np.sum(a * b, 1)
    for origin, dir in zip(a, d):
        h = np.cross(dir, e2)
        f = dot(e1, h)
        f = np.where(abs(f) > 1e-14, f, np.nan)
        T = origin - P
        u = dot(T, h) / f
        q = np.cross(T, e1)
        v = dot(q, dir) / f
        t = dot(q, e2) / f
        mask = (u >= 0.0) & (v >= 0.0) & (u + v <= 1) & (t > 0.001) & (t < (2.21 - origin[2]) / dir[2])
        result.append(
            [(key[parts[i]], (origin + dir * t[i]).round(4).tolist()) for i in np.flatnonzero(mask)]
        )
    return result


def evaluate():
    areas = {
        "wrist": [(57, 80, 265, 341), (1030, 100, 1242, 344), (565, 63, 789, 140)],
        "shoulder_down": [(100, 760, 302, 974), (1510, 794, 1806, 1080)],
        "left": [(452, 340, 603, 475), (235, 411, 361, 480)],
        "right": [(20, 384, 184, 480)],
    }
    regions = []
    for k, j in areas.items():
        info = []
        for roi in j:
            for outline in outlines(k, roi):
                corners = hit_at_z(k, outline, 2.18)[:, :2]
                info.append(
                    dict(
                        camera=k,
                        pixels=outline.tolist(),
                        area=float(cv.contourArea(outline.astype("f"))),
                        projection=corners.tolist(),
                    )
                )
                print(k, roi, "xy", np.min(corners, 0).round(2), np.max(corners, 0).round(2))
        regions += info
    for k in C:
        filt = []
        for x, y, z, dx, dy, pw in light()["lights"]:
            proj = reflected_led(
                k, [[x + a * dx, y + b * dy, z] for a, b in itertools.product([-0.5, 0.5], repeat=2)]
            )
            filt.append(
                [proj.min(0).round().astype(int).tolist(), proj.max(0).round().astype(int).tolist()]
            )
        print(k, "current", filt)
    for k in C[2:]:
        pts = [np.mean(z["pixels"], axis=0) for z in regions if z["camera"] == k]
        if pts:
            try:
                print(k, occlusions(k, pts))
            except Exception as e:
                print(e)
    write(RESULT / "mirror-rays.json", regions)


if __name__ == "__main__":
    evaluate()
