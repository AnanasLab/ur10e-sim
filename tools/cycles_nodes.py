import bpy, json, os

for k in ("wrist", "shoulder_down", "left", "right"):
    s = bpy.data.scenes[k]
    c = s.camera.data
    print(
        k,
        s.render.resolution_x,
        s.render.resolution_y,
        c.sensor_fit,
        c.lens,
        c.sensor_width,
        c.shift_x,
        c.shift_y,
        s.render.pixel_aspect_x,
        s.render.pixel_aspect_y,
        s.render.use_compositing,
    )
    if s.use_nodes and s.node_tree:
        for v in s.node_tree.nodes:
            print(
                "node",
                v.name,
                v.type,
                v.image.name if getattr(v, "image", None) else "-",
                getattr(v, "scene", None),
            )
for m in bpy.data.materials:
    if any(k in m.name for k in ("LED", "board", "Acrylic", "room", "PMMA", "Room")):
        print("mat", m.name)
        for n in m.node_tree.nodes if m.use_nodes else []:
            print(
                " ",
                n.type,
                getattr(n, "image", "-"),
                [
                    (i.name, i.default_value if i.type == "VALUE" else list(i.default_value))
                    for i in n.inputs
                    if i.name
                    in (
                        "Color",
                        "Base Color",
                        "Emission Strength",
                        "Transmission Weight",
                        "Roughness",
                        "Coat Weight",
                        "Specular IOR Level",
                        "IOR",
                        "Bump",
                        "Scale",
                        "Distance",
                    )
                    and i.type in ("VALUE", "RGBA")
                ],
            )
for o in bpy.data.objects:
    if any(
        j in o.name
        for j in (
            "finger_pad",
            "C1_fixed_near_led_strip",
            "Piece a2",
            "Ceiling fit",
            "shoulder_down",
            "C2_fixed_far_led_strip",
        )
    ):
        print(o.name, list(o.location), list(o.scale), list(o.rotation_euler), o.hide_render)
for k in ["wrist", "shoulder_down"]:
    s = bpy.data.scenes[k]
    print(k, [o.name for o in s.objects if o.type == "LIGHT"])
    print(
        "room",
        s.world.name,
        [n.type for n in s.world.node_tree.nodes] if s.world.use_nodes else "fixed",
    )
