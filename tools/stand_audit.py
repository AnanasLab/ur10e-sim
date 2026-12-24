"""Examine wall and table alternatives without changing the registered unloaded assembly."""

from tests.geometry import *
import math
from tools.plate import project
from scipy.optimize import least_squares


def wall_model(Q, c0):
    # Positive normals point inward. The side is inclined, top farther out.
    params = {}
    for name, key, sgn in [
        ("near", "guard_near", [1, 0, 0]),
        ("far", "guard_far", [-1, 0, 0]),
        ("robot", "Clear_span_robot", [0, -1, 0]),
        ("outside", "Clear_span_outside", [0, 1, 0]),
    ]:
        v = np.vstack([g["vertices"] for g in STAND[key]]) * 1000
        tilt = np.arcsin(1 / 6)
        n = (np.cos(tilt) * np.array(sgn) + [0, 0, np.sin(tilt)]) @ Q.T
        n0 = Q @ np.array(sgn)
        d = ((v - c0) @ n).max()
        dv = ((v - c0) @ n).min()
        w = float((v @ n).max() - (v @ n).min())
        z = [0.0, TABLE["H"] * 500, TABLE["H"] * 1000]
        params[key] = dict(
            name=name,
            n=n.tolist(),
            inside=d,
            outside=dv,
            thickness_mm=w,
            normal_spread=float(np.max(np.abs(np.array([n @ n - 1])))),
            horizontal_at_z_mm=[float((d - h * np.sin(tilt)) / np.cos(tilt)) for h in z],
        )
        if "Clear" in key:
            checks = []
            for tag in ("a", "b"):
                tkey = f"guard_{name}_panel_" + tag
                a = np.vstack([g["vertices"] for g in STAND[tkey]]) * 1000
                t = (a - c0) @ n
                checks.append(
                    dict(
                        key=tkey,
                        width_mm=float(t.max() - t.min()),
                        gap_to_clear_mm=float(dv - t.max()),
                        combined_width_mm=float(d - t.min()),
                    )
                )
            params[key]["backing"] = checks
    return params


def test_bias(rows, Q, c0):
    # Do side observations alone justify a wider container? Include the independent classes as a check.
    direct = [r for r in rows if r["kind"] == "side"]
    other = [r for r in rows if r["kind"] in ("mid", "bottom")]

    def features(r, key):
        h = ((np.array(r["at"]) - c0) @ Q)[2] / (TABLE["H"] * 1000)
        long = r["part"].startswith("Clear")
        d = np.clip(h, 0, 1)
        if key == "unchanged":
            return [0.0]
        if key == "shift":
            return [1.0]
        if key == "two_shifts":
            return [int(not long), int(long)]
        if key == "remove_sheet":
            return [float(long and r["kind"] != "mid")]
        if key == "tilt":
            return [1 - d]
        if key == "bow":
            return [4 * d * (1 - d)]
        if key == "two_bows":
            return [4 * d * (1 - d) * a for a in (not long, long)]

    out = {}
    for k in ["unchanged", "shift", "two_shifts", "remove_sheet", "tilt", "bow", "two_bows"]:
        x = np.array([features(r, k) for r in direct])
        y = np.array([r["signed_mm"] for r in direct])

        def fit(mask):
            return (
                np.array([4.5])
                if k == "remove_sheet"
                else np.linalg.lstsq(x[mask], -y[mask], rcond=None)[0]
            )

        loo = np.array([y[i] + x[i] @ fit(np.arange(len(y)) != i) for i in range(len(y))])
        b = fit(slice(None))
        ctrl = {}
        for tag in ("mid", "bottom"):
            a = [r for r in other if r["kind"] == tag]
            ctrl[tag] = stats([r["signed_mm"] + np.dot(features(r, k), b) for r in a])
        out[k] = dict(
            coeff_mm=b.tolist(), trials=stats(y + x @ b), leave_one_side_out=stats(loo), crosscheck=ctrl
        )
        print(k, np.round(b, 3), [round(v["rmse"], 3) for v in [stats(loo), *ctrl.values()]])
    return out


def visible_gap(Q, c0):
    # Previously recorded boundary pixels. Used as registration checks only, not a held-out fit.
    obs = [
        (
            "shoulder_down",
            "outside",
            [[[853, 425], [846, 468], [839, 518]], [[1028, 425], [1034, 468], [1041, 518]]],
        ),
        (
            "wrist",
            "robot",
            [[[566, 648], [558, 597], [556, 566]], [[725, 654], [731, 601], [734, 571]]],
        ),
    ]
    edges = []
    results = []
    T_rounded = read(ATLAS / "work/rounded/model.json")["cams"]
    for k, w, uv in obs:
        xy = []
        for tag in ("a", "b"):
            p = "guard_" + w + "_panel_" + tag
            v = np.vstack([g["vertices"] for g in STAND[p]]) * 1000
            x = (v - c0) @ Q
            # Inner slanted edge at the face touching the clear cover.
            axis = np.array([0.0, -1 if w == "robot" else 1, 0.0]) * np.sqrt(35) / 6 + [0, 0, 1 / 6]
            good = (x @ axis) > (x @ axis).max() - 0.12
            low = x[:, 2] < 5
            high = x[:, 2] > 200

            def corner(m):
                a = np.where(m & good)[0]
                return a[np.argmin(abs(x[a, 0]))]

            use = [corner(low), corner(high)]
            xy.append(project(k, I, v[use] / 1000, T=np.array(T_rounded[k])))
            edges.append(dict(key=p, edge_local_mm=x[use].tolist(), px=xy[-1].tolist()))
        for y, b in zip(sorted(xy, key=lambda x: x[0, 0]), np.array(uv)):
            rx = y[0, 0] + (b[:, 1] - y[0, 1]) * np.diff(y[:, 0])[0] / np.diff(y[:, 1])[0]
            results.extend((rx - b[:, 0]).tolist())
    return dict(
        poses="Rounded full-res cameras, not Four",
        observed=obs,
        projected=edges,
        error_px=results,
        stats=stats(results),
    )


def run():
    Q = np.array(TABLE["Q"])
    c0 = 1000 * np.array(TABLE["center"])
    rows = read(RESULT / "touch.json")["rows"]
    walls = wall_model(Q, c0)
    gap = visible_gap(Q, c0)
    dims = np.abs([v["horizontal_at_z_mm"] for v in walls.values()]).reshape(2, 2, 3).sum(1).T
    # z=0 is an extrapolated intersection when there is a small bevel.
    table = read(RESULT / "decomposition.json")["working_surface"]
    test = test_bias(rows, Q, c0)
    a = np.vstack([g["vertices"] for g in STAND["working_surface"]]) * 1000
    z = (a - c0) @ Q
    report = dict(
        table=dict(
            center_mm=c0.tolist(),
            local_bounds_mm=[z.min(0).tolist(), z.max(0).tolist()],
            Q=Q.tolist(),
            H=1000 * TABLE["H"],
        ),
        walls=walls,
        edge_checks=gap,
        clear_xy_by_height_mm=dims.tolist(),
        height_mm=[0.0, 500 * TABLE["H"], 1000 * TABLE["H"]],
        tilt_deg=float(np.rad2deg(np.arcsin(1 / 6))),
        nominal_profiles="wall planes, away from corners; horizontal aperture excludes local hardware and openings",
        closed_contact_errors=test,
        caveat="Fixed planes are from joint photometric and geometric registration. The bias controls are sensitivities of residuals, not extra factual geometry. Inferred bottoms have no independent force measurement.",
    )
    print("dims", dims, "edge errors", gap["stats"])
    write(RESULT / "stand-audit.json", report)


if __name__ == "__main__":
    run()
