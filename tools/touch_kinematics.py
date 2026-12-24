"""Does a common joint-zero bias explain the touch residuals at *unseen* locations?

An identifiability diagnostic only. This module never patches the arm, controller or calibration.
"""

from tests.geometry import *
from tools.stand_audit import wall_model
from scipy.optimize import least_squares


def touchdata():
    selected = sorted(
        [row for row in read(RESULT / "touch.json")["rows"] if row["kind"] != "bottom"],
        key=lambda x: x["id"],
    )
    assert [r["id"] for r in selected] == list(range(1, 37))
    kinds = np.array([r["kind"] for r in selected])
    parts = np.array([r["part"] for r in selected])
    ref = np.array([r["signed_mm"] for r in selected])
    Q = np.array(TABLE["Q"])
    center = np.array(TABLE["center"]) * 1.0e3
    walls = wall_model(Q, center)
    ori = fk(qs, 255)["tool0"]

    # Coordinates of the registered support remain rigid in tool0. The set of
    # minimisers can change when perturbing the joint angles.
    def local(q):
        return (q - ori[:, None, :3, 3] * 1000) @ ori[:, :3, :3]

    tips = local(cache["tips"])
    tools = local(cache["tools"])
    z = Q[:, 2]
    face = np.array([walls[a]["n"] if a in walls else z for a in parts])
    h = np.array(
        [
            walls[a]["inside"]
            if b == "side"
            else walls[a]["outside"]
            if b == "mid"
            else TABLE["H"] * 1.0e3
            if b == "corner"
            else 0.0
            for a, b in zip(parts, kinds)
        ]
    )
    H = np.array([k in ("mid", "corner") for k in kinds])

    def value(x):
        pose = fk(qs + np.radians(x[:6]), 255)["tool0"]
        p = pose[:, :3, :3]
        off = pose[:, :3, 3] * 1000 - center
        n = (face[:, None, :] @ p)[:, 0, :]
        d = np.min((tools @ n[:, :, None])[:, :, 0], axis=1)
        low = tips @ (z @ p)[:, :, None]
        j = low.argmin(1)[:, 0]
        d[H] = np.sum(tips[np.arange(36), j] * n, axis=1)[H]
        if len(x) > 6:
            d += n @ x[6:]
        return d + np.sum(face * off, axis=1) - h

    nominal = value(np.zeros(6))
    # Retain exact surveyed tolerances including the fixed-height rounding
    # convention used in tests.geometry. Use the complete cloud for changes.
    delta = nominal - ref
    print("nominal support convention delta", np.round([delta.min(), delta.max()], 5), flush=True)
    if max(abs(delta)) > 0.012:
        raise ValueError(delta)
    coords = (np.asarray([r["at"] for r in selected]) - center) @ Q
    groups = np.array(
        [
            "floor-" + ("left" if x < -300 else "right" if x > 300 else "centre") if k == "floor" else a
            for a, k, (x, y, z) in zip(parts, kinds, coords)
        ]
    )
    return selected, groups, kinds, lambda x: value(x) - delta, delta


def run():
    data, groups, kinds, f, offset = touchdata()

    def metrics(v):
        return {k: stats(v[kinds == k]) for k in ("floor", "mid", "side", "corner")} | {"all": stats(v)}

    base = f(np.zeros(6))
    out = []
    for limit in (0.025, 0.05, 0.10, 0.25):
        for tool_mm in (0.0, 1.0):
            ext = np.r_[np.full(6, limit), np.full(3, tool_mm)] if tool_mm else np.full(6, limit)

            def fit(mask):
                # scale the prior about a zero perturbation. Limits are
                # counterfactual sweeps, not factory tolerance claims.
                def residual(a):
                    return np.r_[f(ext * a)[mask], 2.2 * a]

                sol = least_squares(
                    residual,
                    np.zeros(len(ext)),
                    bounds=(-1.0, 1.0),
                    xtol=1.0e-7,
                    ftol=1.0e-7,
                    max_nfev=45,
                    diff_step=2.0e-5,
                )
                return sol.x * ext

            a = fit(np.ones(36, bool))
            pred = f(a)
            cv = np.zeros(36)
            folds = []
            for g in np.unique(groups):
                held = groups == g
                t = fit(~held)
                test = f(t)
                cv[held] = test[held]
                folds.append(
                    dict(
                        location=str(g),
                        ids=(np.flatnonzero(held) + 1).tolist(),
                        fit=t.tolist(),
                        test_mm=test[held].tolist(),
                    )
                )
            # Explicitly withhold all lateral contacts to test the direction
            # predicted by independently observed top and floor contacts.
            non_side = fit(kinds != "side")
            side = f(non_side)[kinds == "side"]
            print(
                limit,
                tool_mm,
                "fit, unseen RMS",
                np.round(
                    [
                        stats(pred)["rmse"],
                        stats(cv)["rmse"],
                        stats(cv[kinds == "side"])["rmse"],
                        stats(side)["rmse"],
                    ],
                    3,
                ),
                "within",
                stats(cv)["within_3"],
                flush=True,
            )
            out.append(
                dict(
                    limit_deg=limit,
                    tool_mm=tool_mm,
                    fit=a.tolist(),
                    train=metrics(pred),
                    test=metrics(cv),
                    folds=folds,
                    test_mm=cv.tolist(),
                    side_test_from_non_side=stats(side),
                    non_side_fit=non_side.tolist(),
                )
            )
    doc = dict(
        units=["joint perturbations in degrees", "translation in mm in tool0"],
        n_folds=len(set(groups)),
        group=groups.tolist(),
        nominal=metrics(base),
        reference_mm=base.tolist(),
        convention_mm=offset.tolist(),
        results=out,
    )
    write(RESULT / "touch-kinematics.json", doc)


if __name__ == "__main__":
    run()
