"""Independent, depth-supported checks in UR Base. Extract the static SH3 residual from full PLY."""

import numpy as np, cv2 as cv
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sorbonne.paths import *
from plyfile import PlyData
from collections import Counter
import hashlib, zipfile

home = Path.home() / "robot-splat-v2"
scene = home / "outputs/sorbonne-scene-only.4c53qj/point_cloud_scene_only.ply"
full = home / "splat_urbase/point_cloud.ply"
checkpoint = full.with_name("checkpoint.pt")
meta = read(ART / "table.json")
Q = np.array(meta["Q"])
center = np.array(meta["center"])


def cut(xyz, extent, scale):
    def box(lo, hi):
        return ((xyz + extent >= lo) & (xyz - extent <= hi)).all(1)

    remove = (
        box([-0.87, -1.24, -1.12], [0.87, -0.27, 0.14])
        | box([-0.32, -0.33, -1.12], [0.32, 0.32, 0.16])
        | box([-0.58, -1.07, -0.12], [0.58, 0.42, 1.35])
    )
    remove |= box([-0.81, -1.18, 1.06], [0.81, -1.04, 1.22]) | box(
        [-0.15, -1.3, 0.44], [0.15, -0.99, 1.27]
    )
    for x in [-0.73, 0.73]:
        remove |= box([x - 0.07, -1.18, -0.82], [x + 0.07, -1.04, 1.22]) | box(
            [x - 0.18, -1.18, 0.56], [x + 0.18, -0.72, 0.99]
        )
    remove |= box([-0.63, -0.38, -5], [0.63, 0.37, -0.26])
    # Floor/East/Back are modeled with separate captured textures.
    remove |= (xyz[:, 2] < -0.802) | (xyz[:, 0] > 0.998) | (xyz[:, 1] > 0.907)
    return ~remove & (np.max(abs(xyz), axis=1) < 9) & (scale.max(1) < 0.45)


def field(path):
    v = PlyData.read(path, mmap="r")["vertex"].data

    def stack(k, n):
        return np.stack([v[k + str(i)] for i in range(n)], 1)

    xyz = np.column_stack([v[k] for k in "xyz"])
    op = 1 / (1 + np.exp(-np.clip(v["opacity"], -70, 70)))
    print("field", path, len(v), v.dtype.names[-9:])
    mask = (op > 0.2) & (np.max(abs(xyz), axis=1) < 7)
    tree = cKDTree(xyz[mask], leafsize=32)
    if path == scene:
        s = np.exp(np.clip(stack("scale_", 3), -20, 5))
        mask2 = cut(xyz, np.minimum(0.12, 2 * s.max(1, keepdims=True)), s) & (op > 0.05)
        qu = stack("rot_", 4)[mask2]
        x = xyz[mask2]
        rot = Rotation.from_quat(np.roll(qu, -1, axis=1)).as_matrix() * s[mask2, None, :]
        cov = rot @ rot.transpose(0, 2, 1)
        sh = np.column_stack(
            [
                stack("f_dc_", 3)[mask2],
                stack("f_rest_", 45)[mask2].reshape(-1, 3, 15).transpose(0, 2, 1).reshape(-1, 45),
            ]
        )
        field = np.column_stack(
            [
                x,
                cov[:, 0, 0],
                cov[:, 0, 1],
                cov[:, 0, 2],
                cov[:, 1, 1],
                cov[:, 1, 2],
                cov[:, 2, 2],
                op[mask2],
                sh,
            ]
        ).astype("f")
        print("residual", field.shape)
        np.save(ART / "room-sh3.npy", field)
    return tree, len(v)


trees = [field(p) for p in (full, scene)]
raw = home / "frameset_urbase"
split = read(full.with_name("split.json"))
frames = read(raw / "frameset.json")["frames"]
aligned = {x["name"]: x for x in frames}
reg = np.array(read(home / "alignment/scan_to_urbase.json")["T_4x4_sim3"])
extra = []
deviation = []
for r in read(home / "frameset_refined/frameset.json")["frames"]:
    M = np.array(r["world_to_camera"]) @ np.linalg.inv(reg)
    if r["name"] in aligned:
        deviation.append(float(np.max(abs(aligned[r["name"]]["world_to_camera"] - M))))
    else:
        extra.append(dict(r, world_to_camera=M.tolist()))
print("registration", len(extra), np.percentile(deviation, [0, 50, 100]))
write(RESULT / "recovered_views.json", dict(reg_error=deviation, views=extra))
frames = frames + extra
rows = []
allpoints = []
for i, r in enumerate(frames):
    d = np.load(raw / r["depth"])
    C = np.load(raw / r["confidence"])
    h, w = d.shape
    img = cv.imread(str(raw / r["name"]), cv.IMREAD_REDUCED_COLOR_8)
    K = np.array(r["intrinsics"])
    X = np.linalg.inv(r["world_to_camera"])
    y, x = np.where((C >= 2) & (d > 0.1) & (d < 6.0))
    idx = np.linspace(0, len(y) - 1, min(len(y), 1500), dtype=int)
    x = x[idx]
    y = y[idx]
    rays = (
        np.column_stack(
            [(x + 0.5) * r["width"] / w - 0.5, (y + 0.5) * r["height"] / h - 0.5, np.ones(len(x))]
        )
        @ np.linalg.inv(K).T
    )
    pos = (rays * d[y, x, None]) @ X[:3, :3].T + X[:3, 3]
    local = (pos - center) @ Q
    sel = (abs(local[:, 0]) < 0.56) & (abs(local[:, 1]) < 0.23) & (abs(local[:, 2]) < 0.06)
    allpoints.extend(local[sel, 2] * 1e3)
    if len(pos) == 0:
        continue
    D = [t.query(pos, k=1, workers=1)[0] * 1000 for t, n in trees]
    rows.append(
        dict(
            name=r["name"],
            mode=r["mode"],
            split=next((k for k, a in split.items() if r["name"] in a), "other"),
            n=len(pos),
            rgb_mean=float(img.mean()),
            exposure=r["source"].get("exposureDuration"),
            height_n=int(sel.sum()),
            depth_to_3m_mm=float(np.median(D[0])),
            depth_to_scene_mm=float(np.median(D[1])),
        )
    )


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


summary = dict(
    sources=[dict(path=str(p), sha256=digest(p), count=t[1]) for p, t in zip((full, scene), trees)],
    checkpoint=dict(
        path=str(checkpoint), sha256=digest(checkpoint), zip=zipfile.is_zipfile(checkpoint)
    ),
    residual=len(np.load(ART / "room-sh3.npy", mmap_mode="r")),
    table_height_p10_50_90_mm=np.percentile(allpoints, [10, 50, 90]).tolist(),
    table_n=len(allpoints),
    n=len(rows),
    groups={},
)
for k in ("train", "holdout", "other"):
    a = [r for r in rows if r["split"] == k]
    if a:
        summary["groups"][k] = dict(
            n=len(a),
            depth_full_median_mm=float(np.median([r["depth_to_3m_mm"] for r in a])),
            depth_scene_median_mm=float(np.median([r["depth_to_scene_mm"] for r in a])),
        )
write(RESULT / "scan.json", summary)
write(RESULT / "scan_frames.json", rows)
print(summary)
