"""Export just the archived fiducials. Coordinates are already in UR Base metres."""

import bpy, json, os, numpy as np
from pathlib import Path

art = Path.cwd() / "artifacts" / "markers"
art.mkdir(exist_ok=True)
coll = bpy.data.collections["Calibration"]
out = []
for o in coll.objects:
    if o.type != "MESH":
        continue
    print(
        o.name,
        o.hide_render,
        tuple(round(x, 5) for x in o.location),
        tuple(round(x, 5) for x in o.dimensions),
        len(o.data.vertices),
        [m.name for m in o.material_slots],
    )
    a = o.data
    a.calc_loop_triangles()
    for i, m in enumerate(a.materials):
        diff = m.diffuse_color[:3]
        tex = None
        if m.use_nodes:
            for n in m.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    diff = n.inputs["Base Color"].default_value[:3]
                if n.type == "TEX_IMAGE":
                    p = art / (Path(n.image.name).stem + ".png")
                    n.image.save_render(str(p))
                    tex = "artifacts/markers/" + p.name
        v = []
        for tri in a.loop_triangles:
            if tri.material_index != i:
                continue
            for j in tri.loops:
                pt = a.vertices[a.loops[j].vertex_index]
                uv = a.uv_layers.active.data[j].uv if a.uv_layers.active else [0.0, 0.0]
                xyz = o.matrix_world @ pt.co
                n = o.matrix_world.to_3x3() @ tri.normal
                v.append([*xyz, *n, *uv])
        if v:
            out.append(
                dict(
                    path=o.name,
                    material="tag",
                    owner="",
                    data=v,
                    tex=tex,
                    rough=0.65,
                    metal=0.0,
                    diffuse=diff,
                )
            )
            p = np.array(v)
            print("export", tex, p[:, :3].min(0).round(3), p[:, :3].max(0).round(3))
(art / "meshes.json").write_text(json.dumps(out))
