"""Static interior of the measured stand in the tilted table frame, metres.

The inside faces define the nominal trapezoidal workspace. Intersect with the
actual collision volume to account for local intrusions, including corners
and fasteners. This is purely geometric. No part of it is used as a solver
constraint or a robot command.
"""

from functools import lru_cache
import numpy as np
from .model import TABLE, STAND

WALL_HEIGHT = float(TABLE["H"])
_PLANE_AXES = (
    ("guard_near", 1, 0),
    ("Clear_span_outside", 1, 1),
    ("guard_far", -1, 0),
    ("Clear_span_robot", -1, 1),
)


@lru_cache(maxsize=1)
def _hulls():
    q = np.asarray(TABLE["Q"])
    o = np.asarray(TABLE["center"])
    parts = []
    faces = {}
    for key, gs in STAND.items():
        if key == "working_surface":
            continue
        vs = []
        for g in gs:
            v = (np.asarray(g["vertices"]) - o) @ q
            if np.max(v[:, 2]) < -1e-8:
                continue
            f = np.asarray(g["faces"])
            edges = np.unique(
                np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0
            )
            parts.append((key, v, edges, v[:, 2].min(), v[:, 2].max()))
            vs.append(v)
        if vs:
            faces[key] = np.vstack(vs)
    # Inclination from the 35 mm offset over 210 mm of panel. Work from
    # actual inner hull supports, including both transparent overlays.
    c = np.sqrt(35.0) / 6
    base = []
    for key, sign, axis in _PLANE_AXES:
        n = np.array([0.0, 0.0, 1.0 / 6])
        n[axis] = sign * c
        base.append(float(np.max(faces[key] @ n) * sign / c))
    return parts, np.array(base)


def inside_limits(z=0.0):
    """Return xmin, ymin, xmax, ymax at local height z [m] before corner intrusions."""
    if not np.isscalar(z) or not np.isfinite(z) or not 0 <= z <= WALL_HEIGHT:
        raise ValueError(f"Height must be within [0, {WALL_HEIGHT}] m")
    return _hulls()[1] + (float(z) / np.sqrt(35.0)) * np.array([-1.0, -1.0, 1.0, 1.0])


def _shadow(v, edges, low, high):
    # The footprint of a clipped convex polyhedron is the convex hull of
    # retained vertices and all crossings with the two horizontal planes.
    import shapely as sh

    a, b = v[edges[:, 0]], v[edges[:, 1]]
    points = [v[(v[:, 2] >= low) & (v[:, 2] <= high), :2]]
    for z in (low, high) if high != low else (low,):
        mask = (a[:, 2] < z) != (b[:, 2] < z)
        x, y = a[mask], b[mask]
        points.append(x[:, :2] + (y[:, :2] - x[:, :2]) * ((z - x[:, 2]) / (y[:, 2] - x[:, 2]))[:, None])
    return sh.convex_hull(sh.multipoints(np.vstack(points)))


@lru_cache(maxsize=64)
def _zone(low, high):
    import shapely as sh

    bound = sh.box(*inside_limits(low))
    blocks = []
    for k, v, edges, mn, mx in _hulls()[0]:
        if mx < low or mn > high:
            continue
        shape = _shadow(v, edges, low, high)
        if not shape.is_empty and bound.intersects(shape):
            blocks.append(shape)
    if blocks:
        obstacle = sh.union_all(blocks, grid_size=1.0e-7)
        bound = sh.difference(bound, obstacle, grid_size=1.0e-7)
    # Exclude isolated voids inside screw heads or beyond a fitted edge.
    return next(g for g in sh.get_parts(bound) if g.covers(sh.Point(0.0, 0.0)))


def workspace(z=0.0, *, top=None, margin=0.0):
    """Shapely area for a point or the centre of a vertical cylinder.

    z and top denote lower and upper heights above the tilted table. With
    top=None this is a single plane. margin is an inward radius in metres.
    Returns an empty geometry if no location remains. Stand only, no props,
    robot, uncertainty or motion allowance. Touches are allowed on boundaries.
    """
    inside_limits(z)
    if top is None:
        top = z
    inside_limits(top)
    if top < z or not np.isscalar(margin) or not np.isfinite(margin) or margin < 0:
        raise ValueError("Expected top >= z and finite margin >= 0")
    zone = _zone(float(z), float(top))
    return zone.buffer(-float(margin), quad_segs=64) if margin else zone
