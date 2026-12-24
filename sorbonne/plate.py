"""Spatially varying transmission of the deck on the native MuJoCo mirror.

The renderer can have an opaque planar reflector or transparent geometry, but
not both effects on the same native plane. Approximate the support underneath
from actual rail projections. Ambient occlusion depends on fixed object poses.
Neither a photo nor a reflected light is in this texture.
"""

from functools import lru_cache
import numpy as np
import cv2 as cv
from .model import TABLE, STAND, table_pose

W, H = 1536, 768
EXTENT = 1.494, 0.738
TEX = "deck_support"


@lru_cache(maxsize=1)
def support():
    x, y = np.meshgrid(
        ((np.arange(W, dtype="f") + 0.5) / W - 0.5) * EXTENT[0],
        (0.5 - (np.arange(H, dtype="f") + 0.5) / H) * EXTENT[1],
    )
    # Masks computed from the actual tops of the extrusion and slot surfaces.
    rails = np.zeros((H, W), "u1")
    lines = np.zeros_like(rails)
    for k, parts in STAND.items():
        if not k.startswith(("table_mid_frame", "table_x_rail", "table_y_rail")):
            continue
        for g in parts:
            p = (np.array(g["vertices"]) - TABLE["center"]) @ np.array(TABLE["Q"])
            if p[:, 2].max() < -0.010:
                continue
            u = np.array([W, H]) * (p[:, :2] * [1.0 / EXTENT[0], -1.0 / EXTENT[1]] + 0.5)
            cv.fillConvexPoly(lines if "slot" in k else rails, cv.convexHull(np.int32(np.rint(u))), 255)
    rr = cv.GaussianBlur(rails.astype("f") / 255, (0, 0), 3.2)
    mm = cv.GaussianBlur(lines.astype("f") / 255, (0, 0), 2.1)
    # Tapered walls start at these four measured inner edges in table coordinates.
    edge = np.minimum(abs(abs(x) - 0.65451), abs(abs(y) - 0.27496))
    wall = np.exp(-edge / 0.032)
    return x, y, rr, mm, wall


def fixed_key(items):
    return tuple(
        (k, np.asarray(items[k]["pose"], dtype=float).tobytes())
        for k in ("board", "clock")
        if k in items and items[k].get("builtin")
    )


def distance(items, x, y):
    # Signed planar distance to the two rectangular feet in the actual placement.
    d = np.full(x.shape, 1.0, "f")
    for k in ("board", "clock"):
        item = items.get(k)
        if not item or not item.get("builtin") or not item["fixed"]:
            continue
        a = np.linalg.inv(item["pose"]) @ table_pose()
        l, r, h = np.array(item["size"]) * 0.5
        u = np.abs(a[0, 0] * x + a[0, 1] * y + a[0, 3]) - l
        v = np.abs(a[1, 0] * x + a[1, 1] * y + a[1, 3]) - r
        w = np.abs(a[2, 0] * x + a[2, 1] * y + a[2, 3]) - h
        q = np.maximum(u, 0.0) ** 2 + np.maximum(v, 0.0) ** 2 + np.maximum(w, 0.0) ** 2
        np.minimum(d, np.sqrt(q), out=d)
    return d.astype("f")


def pixels(items, parameters, d=None):
    if not parameters:
        return np.full((H, W, 3), 255, "u1")
    x, y, r, m, w = support()
    if d is None:
        d = distance(items, x, y)
    base, rail, slot, wall, amount, width, edge = parameters
    value = base + r * rail - m * slot
    value *= 1.0 - wall * w
    value *= 1.0 - amount * np.exp(-d / width)
    value *= 1.0 + edge * np.clip((y + 0.275) / 0.55, 0.0, 1.0)
    return np.repeat(np.uint8(np.clip(value * 255.0 + 0.5, 0, 255))[:, :, None], 3, axis=2)


def upload(render, pixels):
    from .mj import mj

    m = render.m
    j = m.texture(TEX).id
    assert (m.tex_height[j], m.tex_width[j], m.tex_nchannel[j]) == (H, W, 3)
    start = m.tex_adr[j]
    m.tex_data[start : start + pixels.size] = pixels.ravel()
    render.gl.make_current()
    mj.mjr_uploadTexture(m, render.c, j)


def apply(render, items, settings=None):
    if settings is None:
        from .mjlight import parameters

        settings = parameters()
    params = settings.get("plateTone")
    if not params:
        return
    key = fixed_key(items)
    if getattr(render, "plate_key", None) != key:
        upload(render, pixels(items, params))
        render.plate_key = key
