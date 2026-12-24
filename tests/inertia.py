"""Off-axis tumbling pieces. API velocities are at each prop origin in UR Base."""

from sorbonne import *
from sorbonne.model import *


def tumbling(engine):
    items = []
    for i, k in enumerate("pnbrqk"):
        items.append(
            dict(
                name="spin_" + k,
                kind="piece",
                symbol=k,
                pos=at_table(0.14 * (i - 2.5), -0.11, 0.47),
                quat=R.from_rotvec([0.2, 0.3, 0.4]).as_quat(),
                velocity=[0.02, -0.04, 0.01, 1.3, -1.7, 0.76],
                mass=float(PIECES[k]["inertia"]["mass"]),
            )
        )
    errors = {}
    c = Config(engine=engine, robot=False, objects=tuple(items), hz=240)
    with Env(c) as env:
        o, info = env.reset()
        history = []
        for j in range(49):
            row = []
            for name, s in env.specs.items():
                body = info["objects"][name]
                v0 = s["velocity"]
                v = body["velocity"]
                p0 = s["pose"]
                p = body["pose"]
                com, val, M = mass_frame(s)
                r = p[:3, :3] @ com
                r0 = p0[:3, :3] @ com
                vcm = v[:3] + np.cross(v[3:], r)
                vcm0 = v0[:3] + np.cross(v0[3:], r0)
                drift = (
                    p[:3, 3]
                    + r
                    - p0[:3, 3]
                    - r0
                    - vcm0 * j / 240.0
                    - np.array([0, 0, -9.81 * j * (j + 1) / (2 * 240**2)])
                )
                dv = vcm - vcm0 - [0, 0, -9.81 * j / 240.0]

                def momentum(A, w):
                    Q = A[:3, :3] @ M
                    return Q @ (val * (Q.T @ w))

                L, L0 = momentum(p, v[3:]), momentum(p0, v0[3:])
                errors.setdefault(name, []).append(
                    [
                        np.linalg.norm(drift) * 1000,
                        np.linalg.norm(dv) * 1000,
                        np.linalg.norm(L - L0) / np.linalg.norm(L0),
                    ]
                )
                row.append(np.r_[p[:3, :3].ravel(), p[:3, 3], v])
            assert not info["contacts"]
            history.append(row)
            if j < 48:
                o, _, _, _, info = env.step()
    msg = {
        k: dict(
            delta_com_mm=max(x[0] for x in a),
            delta_v_mm_s=max(x[1] for x in a),
            rel_dL=max(x[2] for x in a),
        )
        for k, a in errors.items()
    }
    write(RESULT / f"inertia-{engine}.json", msg)
    for k, s in msg.items():
        print(engine, k, np.round(list(s.values()), 6))
    return np.array(history), np.array(list(errors.values()))


if __name__ == "__main__":
    a, e = tumbling("mujoco")
    b, f = tumbling("isaac")
    df = np.abs(a - b)
    d = dict(
        R_abs_max=float(df[:, :, :9].max()),
        position_max_mm=float(1000 * np.linalg.norm(df[:, :, 9:12], axis=2).max()),
        velocity_max_mm_s=float(1000 * np.linalg.norm(df[:, :, 12:15], axis=2).max()),
        spin_max_rad_s=float(np.linalg.norm(df[:, :, 15:], axis=2).max()),
    )
    write(RESULT / "inertia-pair.json", d)
    print(d)
    for arr in [e, f]:
        assert arr[:, :, 0].max() < 0.05
        assert arr[:, :, 1].max() < 0.1
        assert arr[:, :, 2].max() < 0.05
