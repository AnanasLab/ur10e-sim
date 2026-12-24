"""Visible service loop, a passive shape in the second wrist frame.

The archive contains no cable rod model. Only its centre line and outer
diameter are approximated for the recorded pose range. No solver geometry.
"""

from functools import lru_cache
import numpy as np
from .paths import ROOT, read


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def spline(y, n=91):
    # Uniform cubic Hermite centre line. No dependency on SciPy in Kit.
    s = np.linspace(0, len(y) - 1, n)
    i = np.minimum(len(y) - 2, s.astype(int))
    u = (s - i)[:, None]
    v = 1 - u
    dy = np.gradient(y, axis=0)
    return (
        y[i] * v * v * (1 + 2 * u)
        + y[i + 1] * u * u * (1 + 2 * v)
        + u * v * (v * dy[i] - u * dy[i + 1])
    )


def curves(p):
    t = np.asarray(p["basis"])
    x = spline(np.array(p["xyz_mm"]))
    v = unit(np.gradient(x, axis=0))
    k = unit(np.cross(v, [0.93, -0.35, 0.04]))
    d = spline(np.array(p["half_gap_mm"])[:, None]) * k
    return np.stack([(x + a * d) @ t[:3, :3].T * 0.001 + t[:3, 3] for a in (-1, 1)])


def tube(x, r, n=10):
    v = unit(np.gradient(x, axis=0))
    # Frame transport prevents sudden spinning of the cross-section.
    u = np.empty_like(x)
    u[0] = unit(np.cross(v[0], np.eye(3)[np.argmin(abs(v[0]))]))
    for i in range(1, len(x)):
        y = u[i - 1]
        u[i] = unit(y - v[i] * (v[i] @ y))
    w = np.cross(v, u)
    a = np.arange(n) * np.pi * 2 / n
    nrm = u[:, None] * np.cos(a[:, None]) + w[:, None] * np.sin(a[:, None])
    v = x[:, None] + r * nrm
    b = np.concatenate((v, nrm, np.zeros((*v.shape[:2], 2))), axis=-1)
    f = np.roll(b, -1, axis=1)
    return np.stack((b[:-1], f[:-1], f[1:], f[1:], b[1:], b[:-1]), axis=2).reshape(-1, 8)


@lru_cache(maxsize=1)
def record():
    p = read(ROOT / "configs/harness.json")
    d = np.concatenate([tube(x, p["radius_mm"] * 0.001) for x in curves(p)])
    return dict(
        data=d.astype("f"),
        owner=p["owner"],
        path="/Detail/Harness",
        material="Harness",
        diffuse=[0.008, 0.0075, 0.007],
        metal=0.0,
        rough=0.46,
        tex=None,
    )
