"""Static textured residual, rebuilt solely from the 3DGS checkpoint RGB + expected depth.
All cameras share this single 3D mesh. The physical apparatus is never textured here.
"""

from tools.plate import *
import pickle
from plyfile import PlyData
from scipy.spatial.transform import Rotation

G = RESULT / "gaussian"
RS = ART / "surround"


def field():
    home = Path.home() / "robot-splat-v2"
    cloud = PlyData.read(home / "splat_urbase/point_cloud.ply", mmap="r")["vertex"].data
    keep = np.load(G / "room.npy")

    def xyz(q):
        return np.stack(q, axis=1)

    def trip(name, n):
        return xyz([cloud[name + str(j)][keep] for j in range(n)])

    x = xyz([cloud[k][keep] for k in "xyz"])
    sc = np.exp(np.clip(trip("scale_", 3), -20, 5))
    op = 1 / (1 + np.exp(-np.clip(cloud["opacity"][keep], -70, 70)))
    sh = np.column_stack(
        [trip("f_dc_", 3), trip("f_rest_", 45).reshape(-1, 3, 15).transpose(0, 2, 1).reshape(-1, 45)]
    )
    qu = trip("rot_", 4)
    qu /= np.linalg.norm(qu, axis=1, keepdims=True)
    # Remove out-of-support floaters and the logo on the outside panel.
    norm = np.max(sc, axis=1)
    ok = ~((np.abs(x[:, 0]) < 0.84) & (x[:, 1] > -1.255) & (x[:, 1] < -0.946) & (x[:, 2] < 0.15))
    ok &= ~(
        (np.abs(x[:, 0]) < 0.95)
        & (x[:, 1] > -1.4)
        & (x[:, 1] < 0.35)
        & (x[:, 2] > -0.90)
        & (x[:, 2] < 1.4)
        & (norm > 0.06)
    )
    ok |= (
        (x[:, 0] > -0.685)
        & (x[:, 0] < -0.106)
        & (x[:, 1] > -1.245)
        & (x[:, 1] < -1.153)
        & (x[:, 2] > -0.139)
        & (x[:, 2] < 0.22)
        & (norm < 0.036)
    )
    ok &= (x[:, 2] > -0.875) & (x[:, 0] < 1.115) & (x[:, 1] < 1.035) & (op > 0.060) & (norm < 0.29)
    x, qu, sc, op, sh = [t[ok] for t in (x, qu, sc, op, sh)]
    np.savez(RS / "gaussian.npz", xyz=x, qu=qu, scale=sc, opacity=op, sh=sh.reshape(-1, 16, 3))
    rot = Rotation.from_quat(np.roll(qu, -1, axis=1)).as_matrix() * sc[:, None, :]
    cov = rot @ rot.transpose(0, 2, 1)
    a = np.column_stack(
        [x, cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2], op, sh]
    ).astype("f")
    np.save(RS / "field.npy", a)
    print("SH3", len(a), flush=True)
    return len(a)


def view(name):
    item = G / "probe" / name
    m = np.load(item.with_suffix(".npz"))
    alpha = m["alpha"]
    z = m["depth"]
    T = m["T"]
    K = m["K"]
    c = img(item.with_suffix(".png"))
    z = np.where(np.isfinite(z), z, 0.0)
    # Denoise high-frequency depth only. RGB is always the pristine reconstruction.
    z = cv.medianBlur(z.astype("f"), 5)
    z = cv.bilateralFilter(z, 7, 0.055, 2.4)
    ok = (alpha > 0.75) & (z > 0.29) & (z < 5.4)
    clean = np.clip(c.astype("f") / np.maximum(alpha[:, :, None], 0.60), 0, 255).astype("u1")
    return clean, z, ok, T, K


def occluded(centers, tests):
    mask = np.zeros(len(centers), bool)
    for z, o, T, K in tests:
        h, w = z.shape
        A = (centers - T[:3, 3]) @ T[:3, :3]
        px = A @ K.T
        ix = px[:, 2] > 0.15
        px = px[:, :2] / np.maximum(0.05, px[:, 2:3])
        u, v = (px + 0.5).astype("i").T
        ix &= (u > 1) & (u < w - 2) & (v > 1) & (v < h - 2)
        mask[ix] |= o[v[ix], u[ix]] & (abs(z[v[ix], u[ix]] - A[ix, 2]) < (0.12 + 0.18 * A[ix, 2]))
    return mask


def triangles(name, step, tests, facesize=0.095):
    c, z, ok, T, K = view(name)
    h, w = z.shape
    # Pixel coordinates in each training reconstruction. No 8x8 or folded-board real frames used.
    v, u = np.mgrid[0:h:step, 0:w:step]
    d = z[v, u]
    keep = ok[v, u]
    p = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(K).T
    P = (p * d[:, :, None]) @ T[:3, :3].T + T[:3, 3]
    x, y, a = P.transpose(2, 0, 1)
    # Constrain the proxy to the room, outside all working volume and frame members.
    keep &= ~((abs(x) < 0.79) & (y > -1.19) & (y < -0.30) & (a < 0.145))
    keep &= ~((abs(x) < 0.575) & (y > -1.035) & (y < 0.39) & (a > -0.15) & (a < 1.17))
    keep &= ~((abs(x) < 0.93) & (y > -1.29) & (y < -0.73) & (a < 0.07) & (a > -0.94))
    keep &= ~((abs(x) < 0.36) & (abs(y) < 0.395) & (a < 0.13))
    keep |= (
        (x > -0.685) & (x < -0.106) & (y > -1.245) & (y < -1.153) & (a > -0.139) & (a < 0.22) & ok[v, u]
    )
    keep &= (a > -0.886) & (a < 1.96) & (abs(x) < 5.4) & (abs(y) < 5.4)
    # The original textured floor and walls remain behind the reconstructed details.
    P[:, :, 2] = np.maximum(a, -0.839)
    P[:, :, 1] = np.minimum(y, 0.940)
    P[:, :, 0] = np.minimum(x, 1.036)
    if name.startswith("origin_"):
        off = P - T[:3, 3]
        keep &= np.argmax(abs(off), axis=-1) == np.argmax(abs(T[:3, 2]))
    vertex = np.arange(len(d.ravel())).reshape(d.shape)
    p, q, r, s = vertex[:-1, :-1], vertex[1:, :-1], vertex[1:, 1:], vertex[:-1, 1:]
    faces = np.concatenate([np.stack(k, axis=2).reshape(-1, 3) for k in [(p, q, r), (p, r, s)]])
    faces = faces[keep.ravel()[faces].all(axis=1)]
    coords = P.reshape(-1, 3)[faces]
    dist = d.ravel()[faces]
    length = np.linalg.norm(np.roll(coords, -1, axis=1) - coords, axis=2)
    good = (length.max(1) < facesize * dist.mean(1) + 0.027) & (length.min(1) > 1.0e-5)
    good &= ~occluded(coords.mean(1), tests)
    good &= np.ptp(dist, axis=1) < 0.177 * dist.mean(1) + 0.04
    coords = coords[good]
    faces = faces[good]
    n = np.cross(coords[:, 1, :] - coords[:, 0, :], coords[:, 2, :] - coords[:, 0, :])
    n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
    uv = np.stack([(u + 0.5) / w, 1.0 - (v + 0.5) / h], axis=2)
    content = (
        np.concatenate(
            [coords, np.broadcast_to(n[:, None, :], coords.shape), uv.reshape(-1, 2)[faces]], axis=2
        )
        .reshape(-1, 8)
        .astype("f")
    )
    file = RS / ("view_" + name.replace("+", "P").replace("-", "M") + ".png")
    put(file, c)
    visible = np.zeros(z.shape, "u1")
    # Mark only triangles which made it into the mesh for depth based deduplication.
    if len(faces):
        cv.fillPoly(visible, list(np.stack([u, v], -1).reshape(-1, 2)[faces].astype("i")), 1)
    visible = cv.morphologyEx(visible, cv.MORPH_CLOSE, np.ones((3, 3), "u1"))
    tests.append((z, cv.erode(visible, np.ones((5, 5), "u1")) > 0, T, K))
    print(name, len(faces), round(float(visible.mean()), 4))
    return dict(
        data=content,
        path="/World/StaticRoom/" + file.stem,
        owner="",
        material="Baked_" + file.stem,
        diffuse=[1.0] * 3,
        rough=1.0,
        metal=0.0,
        tex=str(file),
    )


def run():
    RS.mkdir(exist_ok=True)
    n = field()
    tests = []
    meshes = []
    for name, pitch in [
        ("left", 4),
        ("right", 4),
        ("shoulder_down", 9),
        ("origin_x-", 10),
        ("origin_y-", 10),
        ("origin_x+", 11),
        ("origin_y+", 11),
    ]:
        m = triangles(name, pitch, tests)
        if len(m["data"]):
            meshes.append(m)
    with (RS / "proxy.pkl").open("wb") as f:
        pickle.dump(meshes, f, protocol=5)
    write(
        RS / "counts.json",
        dict(gaussians=n, faces={v["material"]: len(v["data"]) // 3 for v in meshes}),
    )


if __name__ == "__main__":
    run()
