"""Exclude reconstructed surfels on the three surfaces represented by baked meshes."""

import numpy as np
from .paths import *


def detached(xyz, support=0.047):
    return (
        (xyz[:, 2] > -0.847 + support) & (xyz[:, 0] < 1.044 - support) & (xyz[:, 1] < 0.948 - support)
    )


def trim_triangles(mesh, support=0.047):
    # Keep triangles crossing the transition to avoid cutting off chair and table legs.
    v = mesh["data"].reshape(-1, 3, 8)
    ok = detached(v[:, :, :3].mean(axis=1), support)
    return dict(mesh, data=v[ok].reshape(-1, 8))


def select(g, profile):
    if not profile:
        return g
    n = profile.get("trim", 0.0)
    if n > 0:
        g = g[detached(g[:, :3], n)]
    # Calibrated exposure of the scanned residual. All SH orders use the same gain.
    a = profile.get("gain", 1.0)
    g[:, 10:13] = g[:, 10:13] * a + (a - 1.0) * 0.5 / 0.28209479
    g[:, 13:] *= a
    return g


def mj_profile():
    f = ART / "light-mj.json"
    return read(f).get("roomProfile", {}) if f.is_file() else {}
