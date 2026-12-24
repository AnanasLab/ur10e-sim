import bpy, json, os
from pathlib import Path

for s in bpy.data.scenes:
    print(
        "SCENE",
        s.name,
        s.camera.name,
        s.view_settings.view_transform,
        s.view_settings.exposure,
        s.cycles.samples,
        s.cycles.max_bounces,
    )
for c in bpy.data.collections:
    for o in c.objects:
        if any(
            k in o.name.lower()
            for k in (
                "wrist",
                "405",
                "shoulder",
                "camera",
                "ceiling fit",
                "linear",
                "housing",
                "splats",
                "led",
                "d415",
                "splat",
            )
        ):
            print(
                c.name,
                o.name,
                o.type,
                o.hide_render,
                o.parent.name if o.parent else None,
                [m.name for m in o.material_slots],
            )
print("LIGHTS")
for o in bpy.data.objects:
    if o.type == "LIGHT":
        print(o.name, o.data.energy, tuple(o.location), o.hide_render)
for m in bpy.data.materials:
    if any(k in m.name for k in ("LED", "board", "Acrylic", "room", "PMMA")):
        print(m.name, [n.type for n in m.node_tree.nodes] if m.use_nodes else "fixed")
