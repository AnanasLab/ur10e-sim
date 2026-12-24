import bpy, json, os
from pathlib import Path

prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()
for d in prefs.devices:
    print("GPU", d.name, d.type)
    d.use = d.type == "OPTIX"
for c in bpy.data.collections:
    print(
        "COL",
        c.name,
        len(c.objects),
        c.hide_render,
        "",
        ",".join(o.name for o in c.objects)[:750]
        if c.name in ("Robot", "Chess | recorded position", "Room lights and unlit strips")
        else "",
    )
s = bpy.data.scenes["wrist"]
bpy.context.window.scene = s
print("POSE", s.camera.data.clip_start, s.camera.matrix_world)
s.cycles.samples = 6
s.cycles.device = "GPU"
s.cycles.use_denoising = True
s.camera.data.clip_start = 0.025
s.render.resolution_percentage = 100
s.render.filepath = str(Path.cwd() / "results" / "cyclescheck.png")
bpy.ops.render.render(scene=s.name, write_still=True)
