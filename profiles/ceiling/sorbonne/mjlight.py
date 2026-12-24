"""Material settings for the MuJoCo fixed function renderer. Lighting is independent of the solver."""

import numpy as np
from .paths import *


def parameters():
    filename = ART / "light-mj.json"
    return read(filename) if filename.exists() else {}


def material(name, p, led):
    n = name.split("__", 1)[-1]
    surface = p.get("surfaces", {}).get(n)
    if surface:
        return surface
    if n.startswith("Baked_view_") and "detail" in p:
        return p["detail"]
    if n == "specular":
        return dict(
            rgba=[p["base"], p["base"] * 1.04, p["base"] * 1.075, 1],
            specular=p["floorShine"],
            reflectance=p["reflection"],
        )
    if n == "board":
        return dict(emission=p["wood"])
    if n == "lacquer":
        return dict(rgba=[0.14, 0.12, 0.10, p["alpha"]], shininess=p["sharp"])
    if n == "Acrylic_guards":
        return dict(rgba=[0.48, 0.526, 0.566, p["short"]], specular=0.085)
    if n == "Frosted_PMMA___long_backing":
        return dict(rgba=[0.51, 0.549, 0.595, p["frost"]], specular=0.04)
    if n == "Clear_PMMA___inner_sheet":
        return dict(rgba=[0.84, 0.85, 0.86, p["clear"]], specular=0.22, shininess=0.88)
    if n == "Acrylic_base":
        return dict(rgba=[0.37, 0.405, 0.44, 0.74], specular=p["floorShine"])
    if n in ("ivory", "pale"):
        return dict(rgba=[0.973, 0.846, 0.665, 1.0], specular=p["piece"], emission=0.072)
    if n == "ebony":
        return dict(specular=p["piece"])
    if n == "burgundy":
        return dict(rgba=[0.184, 0.093, 0.088, 1.0], specular=0.075)
    if n == "strip" and not led:
        return dict(rgba=[0.59, 0.62, 0.64, 1], specular=0.068)
    if n.startswith("Baked_"):
        profile = p.get("roomProfile", {})
        group = {"Baked_Floor": 0, "Baked_East": 1, "Baked_Back": 1}.get(n, 2)
        gain = profile.get("channels", [1.0, 1.0, 1.0])[group]
        return dict(
            rgba=[min(1.0, p["back"] * gain)] * 3 + [1.0],
            specular=0.0,
            emission=profile.get("emission", 0.24),
        )
    return {}


def lamp(p, lights, led):
    for i, L in enumerate(lights):
        power = L[5]
        factor = p["key"] if i == 0 else p["second"] if i == 1 else p["minor"]
        yield power * (0.00585 * p["sun"]) * np.ones(3), power * factor * np.ones(3)
    if led:
        yield np.array([0.92, 0.96, 1.0]) * p["ledDiffuse"], np.array([0.94, 0.97, 1.0]) * p["ledSpec"]


def apply(m, p, L, led, ids):
    for i, name in ids:
        for key, v in material(name, p, led).items():
            getattr(m, "mat_" + key)[i] = v
    for i, (diff, spec) in enumerate(lamp(p, L, led)):
        m.light_diffuse[i] = diff
        m.light_specular[i] = spec
    m.vis.headlight.ambient[:] = p["ambient"]
    m.vis.headlight.diffuse[:] = p["head"]


def install(root, L, led, p=None):
    if p is None:
        p = parameters()
    if not p:
        return

    def fmt(x):
        return " ".join("%.11g" % v for v in np.ravel(x))

    for node in root.find("asset").findall("material"):
        for k, v in material(node.get("name"), p, led).items():
            node.set(k, fmt(v))
    for node, (diff, spec) in zip(root.find("worldbody").findall("light"), lamp(p, L, led)):
        node.set("diffuse", fmt(diff))
        node.set("specular", fmt(spec))
    head = root.find("visual/headlight")
    head.set("ambient", fmt([p["ambient"]] * 3))
    head.set("diffuse", fmt([p["head"]] * 3))
