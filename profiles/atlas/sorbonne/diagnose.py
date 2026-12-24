from .rtx import *
from .paths import *
import numpy as np


def run(g, dest):
    dest.mkdir(exist_ok=True, parents=True)
    # Opaque reference against the back wall; the upper cube sits in direct view above PMMA.
    u = g.stage
    ref = UsdGeom.Cube.Define(u, "/World/OpaqueReference")
    ref.CreateSizeAttr(0.075)
    ref.AddTranslateOp().Set(Gf.Vec3d(0.18, -0.8, 0.12))
    ref.CreateDisplayColorAttr([Gf.Vec3f(1, 0.08, 0.08)])
    vis = ref.CreateVisibilityAttr()
    lights = [(p, p.GetAttribute("inputs:intensity").Get()) for p in g.lights]
    glass = [(p, p.GetAttribute("inputs:specular_transmission_weight").Get()) for p in g.glass]
    out = {}
    print(
        "LIGHTS", [(str(p.GetPath()), v) for p, v in lights], [(str(p.GetPath()), v) for p, v in glass]
    )
    settings = g.settings
    ev = "/rtx/post/tonemap/filmIso"
    iso = settings.get(ev)
    print("ISO", iso)

    def sample(tag, total, spec, ind=True, light=1.0, transmit=True, exposure=1.0, marker=False):
        g.bounces(total, spec, ind)
        vis.Set("inherited" if marker else "invisible")
        for p, val in lights:
            attr(p, "inputs:intensity", val * light)
        for p, val in glass:
            attr(p, "inputs:specular_transmission_weight", val if transmit else 0.0)
        if iso is not None:
            settings.set_float(ev, float(iso) * exposure)
        obs = []
        for j in range(7):
            g.draw(1)
            rgb = {k: v.get_data(do_array_copy=True)[:, :, :3] for k, v in g.rgb.items()}
            obs.append(
                {
                    k: dict(
                        mean=float(a.mean()),
                        std=float(a.std()),
                        white=float((a > 250).mean()),
                        max=int(a.max()),
                    )
                    for k, a in rgb.items()
                }
            )
        print(tag, {k: round(s["mean"], 1) for k, s in obs[-1].items()})
        for k, a in rgb.items():
            Image.fromarray(a).save(dest / f"{tag}-{k}.png")
        out[tag] = dict(
            total=total,
            spec=spec,
            indirect=ind,
            light=light,
            transmission=transmit,
            iso=settings.get(ev),
            marker=marker,
            raw=obs,
        )
        write(dest / "diagnostic.json", out)

    sample("full", 10, 10)
    sample("short", 1, 1)
    sample("direct", 1, 1, False)
    sample("opaque", 1, 1, transmit=False, marker=True)
    sample("iso", 1, 1, exposure=4.0, marker=True)
    sample("lights4", 1, 1, light=4.0, marker=True)
    sample("total1", 1, 10, marker=True)
    sample("spec1", 10, 1, marker=True)
    sample("full_opaque", 10, 10, transmit=False, marker=True)
    sample("dark_control", 10, 10, light=0.0, marker=True)
    sample("ev_control", 10, 10, exposure=4.0, marker=True)
    for i in (2, 3, 4, 5, 6, 8):
        sample("b" + str(i), i, i)
    sample("back", 10, 10)
    return list(out)
