"""Independent gripper-only recovery, plus tests of bias in wall and TCP hypotheses.

There is no force, PRE, label or torque in the supplied joint rows. The mapping below
is the prior annotation from PanelAngle. Floor-edge coincidences are kept out of the fit.
"""

from tests.geometry import *
from sorbonne.cycles import plain
from tools.stand_audit import wall_model
from scipy.optimize import least_squares
from tools.plate import project
from collections import defaultdict

RIGID = np.sqrt(35) / 6
UP = 1.0 / 6
AX = {
    "guard_far": [1, 0, 0],
    "guard_near": [-1, 0, 0],
    "Clear_span_robot": [0, 1, 0],
    "Clear_span_outside": [0, -1, 0],
}
sign = np.array([[1, -1], [-1, -1], [-1, 1], [1, 1]])


def unit(x):
    return x / np.linalg.norm(x)


def frame():
    # Orthogonal distances, re-evaluating the hull support per trial plane.
    hull = cache["tools"][12:25]

    def normal(u):
        return unit(np.r_[u[:2], 1.0])

    def f(u):
        return np.min(hull @ normal(u), axis=1) - u[2]

    fit = least_squares(f, [0.0, 0.0, -143.0], x_scale=[0.01, 0.01, 2.0])
    z = normal(fit.x)
    tips = cache["tips"]
    P = tips[np.arange(36), np.argmin(tips @ z, 1)]
    corners = P[:12].reshape(3, 4, 3)
    means = corners.mean(0)
    mid = means.mean(0)
    newbase = mid - z * (mid @ z - fit.x[2])
    x = unit(sign[:, 0] @ means)
    y = unit(np.cross(z, x))
    x = np.cross(y, z)
    Q = np.array([x, y, z]).T
    # Height is measured independently of the horizontal aperture. The inner
    # clear sheet starts one frosted panel thickness towards the interior.
    top = np.r_[P[:12] @ z, P[25:29] @ z - [0.0, 7 * UP, 0.0, 7 * UP]] - fit.x[2]
    H = np.median(top)
    tests = []
    for group in range(4):
        cloud = corners[:, group]
        pairs = np.array([np.linalg.norm(a - b) for a, b in itertools.combinations(cloud, 2)])
        tests.append(
            dict(
                ids=np.arange(1 + group, 13, 4),
                mean=cloud.mean(0),
                repeat_diameter_mm=pairs.max(),
                mean_pair_mm=pairs.mean(),
            )
        )
    return dict(
        Q=Q,
        base=newbase,
        plane_offset_mm=fit.x[2],
        height=H,
        top_mm=top,
        repeat=tests,
        floor_signed_mm=f(fit.x),
        floor=stats(f(fit.x)),
        tips=P,
    )


def boundaries(rows, Fm):
    Q = Fm["Q"]
    base = Fm["base"]
    H = Fm["height"]
    walls = wall_model(np.array(TABLE["Q"]), np.array(TABLE["center"]) * 1e3)
    data = {}
    tilt = UP
    scale = RIGID
    for part, sgn in AX.items():
        out = Q @ np.array(sgn)
        n = scale * out - tilt * Q[:, 2]
        measurements = []
        for r in rows:
            if r["part"] != part:
                continue
            i = r["id"] - 1
            if r["kind"] == "mid":
                tip = Fm["tips"][i]
                thickness = 7.0 if part.startswith("Clear") else 0.0
            else:
                cloud = cache["tools"][i]
                tip = cloud[np.argmax(cloud @ n)]
                thickness = 11.5 if part.startswith("Clear") else 7.0
            level = (tip - base) @ Q[:, 2]
            outer = ((tip - base) @ n + thickness + H * tilt) / scale
            measurements.append(
                dict(
                    id=i + 1,
                    source=r["kind"],
                    height_mm=level,
                    correction_mm=thickness,
                    upper_outer_mm=outer,
                )
            )
        fit = [r for r in measurements if r["source"] != "bottom"]
        x = np.array([r["upper_outer_mm"] for r in fit])
        v = float(np.mean(x))
        t = 11.5 if part.startswith("Clear") else 7.0
        inside = v - t / scale
        near = inside - H * tilt / scale
        a = np.vstack([g["vertices"] for g in STAND[part]]) * 1e3
        wn = -np.array(walls[part]["n"])
        cutoff = (a @ wn).min()
        at = (cutoff - (base + Q[:, 2] * H) @ wn) / (out @ wn)
        resid = []
        for q in measurements:
            q["fit_mm"] = float((v - q["upper_outer_mm"]) * scale)
            if q["source"] != "bottom":
                q["leave_out_mm"] = q["fit_mm"] * len(x) / (len(x) - 1)
        data[part] = dict(
            rows=measurements,
            fitted_upper_outer_extent_mm=v,
            at_upper_inner_mm=inside,
            at_floor_mm=near,
            registered_upper_inner_mm=at,
            registration_difference_mm=at - inside,
            scatter_over_contacts_mm=np.ptp(x),
        )
    return data


def translations(rows):
    # A rigid translation in tool0 coordinates affects the support linearly.
    # This even permits more motion than the measured lateral mount tolerance.
    Q = np.array(TABLE["Q"])
    T = fk(qs, 255)["tool0"]
    res = []
    X = []
    y = []
    tag = []
    parts = []
    for b in rows:
        key = b["part"]
        kind = b["kind"]
        if kind == "bottom":
            continue
        n = Q @ (-RIGID * np.array(AX[key]) + [0.0, 0.0, UP]) if key in AX else Q[:, 2]
        X.append(n @ T[b["id"] - 1, :3, :3])
        y.append(b["signed_mm"])
        parts.append(key)
        tag.append(kind)
    X = np.array(X)
    y = np.array(y)
    tag = np.array(tag)
    parts = np.array(parts)

    def score(y):
        return {k: stats(y[tag == k]) for k in ("floor", "side", "mid", "corner")}

    for name in ("original", "floor", "without_sides", "sides", "all", "bounded"):
        if name == "original":
            t = np.zeros(3)
        else:
            use = {
                "floor": tag == "floor",
                "without_sides": tag != "side",
                "sides": tag == "side",
                "all": tag != "",
                "bounded": tag != "",
            }[name]
            limit = 1.0 if name == "bounded" else np.inf
            t = least_squares(lambda x: X[use] @ x + y[use], np.zeros(3), bounds=(-limit, limit)).x
        res.append(dict(mode=name, tcp_delta_mm=t, error=score(y + X @ t)))
        print(name, t.round(2), np.round([a["rmse"] for a in res[-1]["error"].values()], 2))
    predictions = []
    for key in AX:
        use = (tag == "side") & (parts != key)
        hold = (tag == "side") & (parts == key)
        t = np.linalg.lstsq(X[use], -y[use], rcond=None)[0]
        predictions.extend((y[hold] + X[hold] @ t).tolist())
    return dict(fits=res, side_leave_one_wall_out=stats(predictions))


def execute():
    rows = read(RESULT / "touch.json")["rows"]
    assert len(rows) == 48
    Fm = frame()
    W = boundaries(rows, Fm)
    inside = (
        np.array([[r["at_floor_mm"], r["at_upper_inner_mm"]] for r in W.values()])
        .reshape(2, 2, 2)
        .sum(1)
    )
    diag = translations(rows)
    valid = [
        q["leave_out_mm"] for w in W.values() for q in w["rows"] if q.get("leave_out_mm") is not None
    ]
    for k, data in W.items():
        print(
            k,
            round(data["registration_difference_mm"], 2),
            [round(x["upper_outer_mm"], 1) for x in data["rows"]],
        )
    print(
        "nominal bottom/top derived from recorded q",
        inside.round(2),
        Fm["floor"],
        "top",
        round(Fm["height"], 2),
        "LOO",
        stats(valid),
    )
    fcor = read(RESULT / "finite.json")["rows"]
    base = 1e3 * np.array(TABLE["center"])
    Q = np.array(TABLE["Q"])
    touches = []
    for r in rows:
        t = next(b for b in fcor if b["id"] == r["id"] and b["part"] == r["part"])
        pt = np.array(r["at"])
        v = dict(
            **r,
            local_mm=(pt - base) @ Q,
            joints_rad=qs[r["id"] - 1],
            on_mesh_mm=np.array(t["on_stand"]) * 1e3,
            nearest_link=t["link"],
            finite_mm=t["finite_mm"],
            camera_px={k: project(k, I, pt * 0.001) for k in CAMERAS},
        )
        touches.append(v)
    write(
        RESULT / "touch-rebuild.json",
        plain(
            dict(
                fk=Fm,
                walls=W,
                interior=inside,
                cross_check=stats(valid),
                model_bias=diag,
                touches=touches,
            )
        ),
    )
    with open(RESULT / "contacts.csv", "w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "id",
                "kind",
                "part",
                "inferred",
                "reference",
                "x_base_mm",
                "y_base_mm",
                "z_base_mm",
                "x_table_mm",
                "y_table_mm",
                "z_table_mm",
                "signed_mm",
                "finite_shape_mm",
                "corner_nearest_mm",
                "link",
                "q1_rad",
                "q2_rad",
                "q3_rad",
                "q4_rad",
                "q5_rad",
                "q6_rad",
            ]
        )
        for r in sorted(touches, key=lambda x: (x["id"], x["kind"])):
            plane = {
                "floor": "floor",
                "side": "inside",
                "mid": "outer_top",
                "bottom": "inside",
                "corner": "height",
            }[r["kind"]]
            out.writerow(
                [
                    r["id"],
                    r["kind"],
                    r["part"],
                    int(r["kind"] == "bottom"),
                    plane,
                    *np.round([*r["at"], *r["local_mm"], r["signed_mm"], r["finite_mm"]], 5),
                    r.get("unsigned_surface_distance_mm", ""),
                    r["nearest_link"],
                    *r["joints_rad"],
                ]
            )


if __name__ == "__main__":
    execute()
