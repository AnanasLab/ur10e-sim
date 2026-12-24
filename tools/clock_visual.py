"""Blender background import. Keep exact labelled housing and the generated UVs of both LCDs."""

from pathlib import Path
import numpy as np
import sys, bpy, json, shutil

root = Path(__file__).resolve().parents[1]
src = root / "source/mac/Documents/Codex/2026-12-10/new-chat/outputs/chess/variable/v2"
sys.path.insert(0, str(src))
import leap

dst = root / "artifacts" / "leap"
dst.mkdir(exist_ok=True, parents=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
fixed, paddle = leap.build()


def extract(o, frame):
    mesh = o.data
    mesh.calc_loop_triangles()
    a = np.asarray([v.co[:] for v in mesh.vertices], float)
    vtx = np.asarray([t.vertices[:] for t in mesh.loop_triangles], int).ravel()
    ids = np.asarray([t.loops[:] for t in mesh.loop_triangles], int).ravel()
    normal = np.asarray([n.vector[:] for n in mesh.corner_normals], float)[ids]
    tf = np.array(frame)
    v = a[vtx] @ tf[:3, :3].T + tf[:3, 3] - [0.0, 0.0, 0.020]
    normal = normal @ tf[:3, :3].T
    uv = (a[:, :2] - a[:, :2].min(axis=0)) / np.maximum(np.ptp(a[:, :2], axis=0), 1e-10)
    r = np.column_stack([v, normal, uv[vtx]]).astype("f")
    tri = r[:, :3].reshape(-1, 3, 3)
    good = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 1.0e-13
    return r[np.repeat(good, 3)]


def item(name, p, shade, diff, roughness, tex=None):
    np.save(dst / (name + ".npy"), p, allow_pickle=False)
    return dict(
        name=name, material=shade, diffuse=diff, rough=roughness, tex=tex, triangles=len(p) // 3
    )


slots = []
for j, (o, t) in enumerate(fixed):
    p = extract(o, t)
    if j < 2:
        slots.append(item(["housing", "lid"][j], p, "burgundy", [0.035, 0.008, 0.01], 0.32))
    elif j < 4:
        k = ("left", "right")[j - 2]
        fn = "lcd_" + k + ".png"
        shutil.copyfile(src / "leap" / (k + ".png"), dst / fn)
        slots.append(item("lcd_" + k, p, "screen", [1.0, 1.0, 1.0], 0.26, fn))
    elif j < 7:
        slots.append(item("key_" + str(j - 4), p, "pale", [0.57, 0.53, 0.47], 0.31))
    else:
        slots.append(item("label_" + str(j - 7), p, "marking", [0.85, 0.82, 0.77], 0.43))
for up, angle in [("left", 0.0751), ("right", -0.0751)]:
    slots.append(
        item("paddle_" + up, extract(paddle, leap.paddle_pose(angle)), "pale", [0.57, 0.53, 0.47], 0.31)
    )
(dst / "meshes.json").write_text(json.dumps(slots, indent=2))
print("Clock visuals", [(r["name"], r["triangles"]) for r in slots])
