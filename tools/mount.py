"""Independent check of close and distant objects in the same camera. Uses Four only."""

from tools.gap_image import *
from scipy.optimize import least_squares


def study():
    ref = np.array(SCENE["cams"]["wrist"][0])
    S = last(fk(Q0, 0))

    def pose(b):
        return ref @ mat(b[:3] * 0.001, R.from_rotvec(0.001 * b[3:]).as_quat())

    tips = np.vstack(
        [
            p[[6, 7, 2]] @ S["left_inner_finger_pad"][:3, :3].T + S["left_inner_finger_pad"][:3, 3],
            p[[2, 3, 6]] @ S["right_inner_finger_pad"][:3, :3].T + S["right_inner_finger_pad"][:3, 3],
        ]
    )
    near = np.array(
        [[449.5, 569.5], [428.5, 569.5], [449.5, 649.0], [899.0, 579.5], [920.0, 579.5], [899.0, 656.0]]
    )
    far = np.array(SCENE["obs"]["wrist"])
    corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * [0.21625, 0.21, 0]
    bottom = np.array(
        [at_table(a * 0.65451, b * 0.27496, 0.0) for a, b in [(1, -1), (-1, -1), (-1, 1), (1, 1)]]
    )
    edge = np.array([[140, 87], [1203, 121], [1172, 560], [132, 517]])

    def errors(b):
        return [
            project("wrist", T, P, T=pose(b)) - pts
            for T, P, pts in [(I, tips, near), (B0, corners, far), (I, bottom, edge)]
        ]

    def obj(b):
        a, c, d = errors(b)
        return np.r_[a.ravel() / 3.5, c.ravel() / 0.85, b / [5, 5, 5, 9, 9, 9]]

    fit = least_squares(obj, np.zeros(6), loss="soft_l1")
    report0 = RESULT / "motion/002259/motion.json"
    if report0.exists():
        from .motion import view, grid, CubicSpline

        g = Game("002259")
        q = np.array(g.plan()["q"])
        packet = read(RESULT / "motion/002259/wrist.json")
        info = read(report0)["registration"]["wrist"]
        idx = (np.array([v["t"] for v in packet]) - info["start_s"]) * info["speed_idx_s"]
        good = (idx > 48) & (idx < 180)
        used = np.array([v["good"] for v in packet])[good]
        observed = np.array([v["z"] for v in packet])[good][used]
        Tf = (
            view(CubicSpline(np.arange(len(q)), q)(idx[good]), "wrist")
            @ np.linalg.inv(RIG["wrist"]["T_reference"])
            @ ref
        )
        B = np.array(read(RESULT / "cases/002259/case.json")["placement"]["board"])
        points = (np.linalg.inv(Tf) @ B @ np.vstack([grid.T, np.ones(len(grid))])).transpose(0, 2, 1)[
            :, :, :3
        ][used]

        def moving(b):
            A = np.linalg.inv(ref) @ pose(b)
            return project("wrist", I, points, T=A) - observed

        def combined(b):
            return np.r_[obj(b), moving(b).ravel() / 4.55]

        mixed = least_squares(combined, np.zeros(6), loss="soft_l1")
        print("combined", np.round(mixed.x, 3))
        scores = {}
        for name, value in [("base", np.zeros(6)), ("near", fit.x), ("mixed", mixed.x)]:
            v = [*errors(value), moving(value)]
            scores[name] = {
                k: float(np.mean(np.sum(a * a, axis=1)) ** 0.5)
                for k, a in zip(["tip", "board", "edge", "tracking"], v)
            }
            print(name, scores[name])
        write(
            RESULT / "extrinsic-fit.json",
            dict(
                train="000622 and 002259",
                T=pose(mixed.x).tolist(),
                delta=(np.linalg.inv(ref) @ pose(mixed.x)).tolist(),
                diagnostics=scores,
            ),
        )
    report = dict(
        tip_xy=near.tolist(),
        corners=far.tolist(),
        edge_check=edge.tolist(),
        before=ref.tolist(),
        alternative=pose(fit.x).tolist(),
        change_mm_mrad=fit.x.tolist(),
    )
    for name, value in [("base", np.zeros(6)), ("alternative", fit.x)]:
        delta = errors(value)
        result = {
            k: dict(
                rms=float(np.mean(np.sum(a * a, axis=1)) ** 0.5),
                mean_xy=a.mean(0).tolist(),
                all=a.tolist(),
            )
            for k, a in zip(["near", "far", "floor"], delta)
        }
        report[name + "_residual"] = result
        print(name, np.round(value, 2), np.round([v["rms"] for v in result.values()], 3))
        print(
            "near",
            np.round(delta[0], 1).tolist(),
            "far",
            np.round(delta[1], 1).tolist(),
            "floor",
            np.round(delta[2], 1).tolist(),
        )
    write(RESULT / "mount.json", report)


if __name__ == "__main__":
    study()
