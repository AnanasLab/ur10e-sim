"""Bounds on the common contact tolerance of a rigid table and coplanar caps.

The four candidate tips or the full gripper support are reselected for every
normal. This is a geometric sensitivity analysis, not an estimate of noise.
"""

from tools.touch_rebuild import AX, cache, wall_model, TABLE
from sorbonne.paths import *
from sorbonne.cycles import plain
from scipy.optimize import linprog, least_squares
import numpy as np
from itertools import combinations

Z = np.array(TABLE["Q"])
base = np.array(TABLE["center"]) * 1e3
tips = (cache["tips"] - base) @ Z
points = (cache["tools"] - base) @ Z
W = wall_model(Z, base)
SURFACES = [(i, 0, points[i]) for i in range(12, 25)] + [(i, 1, tips[i]) for i in range(12)]


def certificate(degrees, subset=None):
    rows = SURFACES if subset is None else subset
    delta = np.tan(np.deg2rad(degrees))
    max_norm = np.sqrt(1 + 2 * delta**2)
    lhs = []
    rhs = []
    # Relaxation around the original axes. For s,t in [-delta,delta] the
    # height projection is p_z + s*p_x + t*p_y before normalization.
    # The lower contact inequality applies to EVERY vertex of the tool.
    # The upper contact inequality applies to the minimizing vertex, which
    # may change. The most that any alternate can reduce the nominal
    # vertex projection is bounded uniformly over the slope rectangle.
    robust = []
    for i, level, cloud in rows:
        pivot = cloud[np.argmin(cloud[:, 2])]
        difference = cloud - pivot
        correction = max(0.0, max(delta * np.sum(abs(difference[:, :2]), axis=1) - difference[:, 2]))

        def form(q):
            return [float(q[0]), float(q[1]), -float(level == 0), -float(level == 1)]

        lhs.append([*form(pivot), -max_norm])
        rhs.append(correction - pivot[2])
        for q in cloud:
            if q[2] - pivot[2] > delta * abs(q[:2] - pivot[:2]).sum() + 1.0e-6:
                continue
            lhs.append([*(-np.array(form(q))), -max_norm])
            rhs.append(q[2])
        robust.append(correction)
    ans = linprog(
        [0.0, 0.0, 0.0, 0.0, 1.0],
        np.asarray(lhs),
        np.asarray(rhs),
        bounds=[(-delta, delta)] * 2 + [(None, None)] * 2 + [(0, None)],
        method="highs",
    )
    if not ans.success:
        raise RuntimeError(ans.message)
    g = ans.x
    n = np.r_[g[:2], 1.0]
    scale = np.linalg.norm(n)
    errors = np.array([((cloud @ n).min() - g[2 + level]) / scale for i, level, cloud in rows])
    return dict(
        bound_per_slope_deg=degrees,
        n=len(rows),
        lower_mm=g[-1],
        attained_mm=max(abs(errors)),
        max_switch_mm=max(robust),
        active=[i + 1 for (i, _, _), e in zip(rows, errors) if abs(e) > 0.995 * g[-1]],
        slopes=g[:2],
        angle_deg=np.rad2deg(np.arccos(1.0 / scale)),
        height_floor_mm=g[2] / scale,
        height_top_mm=g[3] / scale,
        signed_mm={str(i + 1): e for (i, _, _), e in zip(rows, errors)},
    )


def lateral():
    observed = read(RESULT / "touch.json")["rows"]
    rows = {}
    for part in AX:
        rec = [v for v in observed if v["kind"] in ("side", "mid") and v["part"] == part]
        x = np.array([r["signed_mm"] for r in rec])
        adjustment = -0.5 * (x.min() + x.max())
        rows[part] = dict(
            ids=[v["id"] for v in rec],
            signed_mm=x,
            lower_mm=0.5 * np.ptp(x),
            adjustment_outwards_mm=adjustment,
            remaining_mm=x + adjustment,
        )
    return rows


def edge():
    # A homogeneous fillet on the rectangular pad has radius at most half the
    # smallest side. For the present support AABB this is 3.75 mm. Thus any
    # such rounding can decrease penetration by at most r*(sqrt(3)-1).
    from tests.geometry import fk, qs, robot_shapes, shape_pose

    poses = fk(qs, 255)
    tools = []
    for k, g in robot_shapes():
        if "pad" not in k:
            continue
        X = poses[k] @ shape_pose(g)
        tools.append((k, X, np.asarray(g["size"]) * 500.0))
    assert len(tools) == 2
    ds = []
    for r in read(RESULT / "touch.json")["rows"]:
        if r["kind"] != "side":
            continue
        part = r["part"]
        i = r["id"] - 1
        n = np.asarray(W[part]["n"])

        def test(r):
            items = []
            for key, t, h in tools:
                v = n @ t[i, :3, :3]
                q = (t[i, :3, 3] * 1e3 - base) @ n - np.dot(abs(v), h - r) - r - W[part]["inside"]
                items.append(q)
            return min(items)

        old = test(0.0)
        new = test(min(min(h) for _, _, h in tools))
        assert abs(old - r["signed_mm"]) < 0.001
        ds.append(dict(id=i + 1, part=part, full_mm=old, round_mm=new, change_mm=new - old))
    return dict(
        rows=ds,
        max_radius_mm=3.75,
        upper_bound_mm=3.75 * (np.sqrt(3) - 1),
        remaining_beyond_3=sum(abs(r["round_mm"]) > 3 for r in ds),
    )


def main():
    report = {}
    for typ, subset in [("parallel", SURFACES), ("floor", SURFACES[:13]), ("tops", SURFACES[13:])]:
        a = report[typ] = [certificate(d, subset) for d in (0.0, 0.5, 1.5, 3.0)]
        print(
            typ,
            [
                (q["bound_per_slope_deg"], round(q["lower_mm"], 4), round(q["attained_mm"], 4))
                for q in a
            ],
        )
    # Do not discard any measurements in the reported fit. Test whether a
    # single transcription or annotation error could explain the discrepancy.
    deletions = []
    for i, _, _ in SURFACES:
        result = certificate(1.5, [q for q in SURFACES if q[0] != i])
        deletions.append(
            dict(omitted=i + 1, lower_mm=result["lower_mm"], attained_mm=result["attained_mm"])
        )
    report["leave_one_out"] = deletions
    print("best one omission", min(deletions, key=lambda t: t["attained_mm"]))
    report["lateral"] = lateral()
    report["rounded"] = edge()
    print("sides", [(k, round(v["lower_mm"], 3)) for k, v in report["lateral"].items()])
    print("fillet", [(q["id"], round(q["round_mm"], 2)) for q in report["rounded"]["rows"]])
    write(RESULT / "touch-bounds.json", plain(report))


if __name__ == "__main__":
    main()
