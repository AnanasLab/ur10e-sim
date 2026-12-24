"""Spatially register lenses using only the two predeclared groups, then test on frozen layouts."""

from tools.motion import *
from scipy.optimize import least_squares


def corners(k, x, B, T=None):
    if T is None:
        T = np.array(SCENE["cams"][k][0])
    gray = cv.cvtColor(x, cv.COLOR_RGB2GRAY)
    u = project(k, B, grid, T=T)
    h = 9 if k in C[:2] else 4
    z = cv.cornerSubPix(
        gray, u.astype("f").reshape(-1, 1, 2).copy(), (h, h), (-1, -1), (3, 35, 0.005)
    ).reshape(-1, 2)
    return z, u


def seed():
    dst = RESULT / "extrinsic-fit.json"
    if not dst.is_file():
        from tools.mount import study

        study()
    return read(dst)


def train():
    T = {}
    diagnostics = {}
    for k in C:
        ref = np.array(SCENE["cams"][k][0])
        base = np.array(seed()["T"]) if k == "wrist" else ref

        def pose(b):
            return base @ mat(b[:3] * 0.001, R.from_rotvec(0.001 * b[3:]).as_quat())

        store = []
        for id in FITS:
            B = np.array(case(id)["placement"]["board"])
            src = real(k, GAMES[id])
            z, u = corners(k, src, B)
            valid = norm(z - u) < (6.5 if k in C[:2] else 3.2)
            store.append((B, z, valid))

        def error(m):
            return np.concatenate([(z - project(k, B, grid, T=m))[valid] for B, z, valid in store])

        def objective(b):
            m = pose(b)
            corn = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * [0.21625, 0.21, 0]
            target = np.array(SCENE["obs"][k])
            a = project(k, B0, corn, T=m) - target
            if k == "shoulder_down":
                a[1] = 0.0
            return np.r_[error(m).ravel() / 1.6, a.ravel() / 1.5, b / [1.35, 1.35, 1.35, 2.1, 2.1, 2.1]]

        opt = least_squares(objective, np.zeros(6), loss="soft_l1")
        if k != "wrist":
            base = pose(opt.x)
        T[k] = base
        diagnostics[k] = dict(
            grid_before=norm(error(ref)).mean(),
            grid_after=norm(error(base)).mean(),
            n=len(error(ref)),
            prior=ref,
            T=base,
            dT=np.linalg.inv(ref) @ base,
        )
        print(k, np.round([diagnostics[k]["grid_before"], diagnostics[k]["grid_after"]], 3))
    write(RESULT / "registration.json", plain(diagnostics))
    write(ART / "extrinsics.json", plain(T))


def check():
    T = read(ART / "extrinsics.json")
    out = {}
    for id in ALL:
        p = case(id)
        B = np.array(p["placement"]["board"])
        out[id] = {}
        for k in C:
            a = img(SETS / id / (k + ".png"))
            z, u = corners(k, a, B)
            good = norm(z - u) < (6.5 if k in C[:2] else 3.2)
            # Omit crossings affected by a moved piece. Mask based on real placements, never RGB residuals.
            from tools.grade import pieces

            specs = objects(Config(chess=True), p["placement"])
            mask = cv.dilate(
                pieces(k, B, specs, T=np.array(SCENE["cams"][k][0])).astype("u1"),
                np.ones((11, 11), "u1"),
            )
            good &= ~mask[z[:, 1].round().astype(int), z[:, 0].round().astype(int)].astype(bool)
            v = project(k, B, grid, T=T[k])
            out[id][k] = dict(
                n=good.sum(),
                nominal=norm(z[good] - u[good]).mean(),
                registered=norm(z[good] - v[good]).mean(),
                bias=(z[good] - v[good]).mean(0),
            )
    write(RESULT / "registration-check.json", plain(out))
    for group in [FITS, CLEAN, EXTRA]:
        print(
            group,
            [
                (
                    k,
                    np.round(
                        np.mean(
                            [[out[id][k][v] for v in ["nominal", "registered"]] for id in group], 0
                        ),
                        2,
                    ),
                )
                for k in C
            ],
        )


if __name__ == "__main__":
    train()
    check()
