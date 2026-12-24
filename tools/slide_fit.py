"""Straight rigid Coulomb reference for a rectangular block on the working surface."""

from tools.slidelab import *
from scipy.stats import qmc
from concurrent.futures import ProcessPoolExecutor

FIT = [
    (0.19, 0.00006),
    (0.43, 0.00006),
    (0.67, 0.00006),
    (-0.64, 0.00008),
    (0.81, 0.00008),
    (0.39, 0.0000),
]
HELD = [
    (0.21, 0.00002),
    (-0.30, 0.00004),
    (0.56, 0.0001),
    (-0.71, 0.00003),
    (0.88, 0.00002),
    (-0.89, 0.0001),
    (0.29, 0.0000),
    (0.62, 0.0000),
]


def grid():
    yield "default", {}
    yield "noslip", dict(noslip_iterations=2)
    for tc in (0.032, 0.040, 0.048, 0.052, 0.059, 0.068, 0.075):
        yield "t" + str(tc), dict(noslip_iterations=2, pair=dict(solreffriction=f"{tc} 1"))
    for i, x in enumerate(qmc.Halton(5, seed=994).random(64)):
        tc = 0.024 + 0.046 * x[0]
        tn = 0.0085 + 0.011 * x[1]
        damp = 0.75 + 1.25 * x[2]
        hard = 0.945 + 0.054 * x[3]
        controls = dict(
            solref=f"{tn:.6f} {damp:.6f}", solreffriction=f"{tc:.6f} 1", solimp=f"{hard:.6f} .999 .0005"
        )
        yield f"fit{i:03d}", dict(noslip_iterations=2, pair=controls, impratio=int(5 + x[4] * 10))


def experiment(args):
    name, p, trials = args
    cfg = Config(robot=False)
    obs = [simulation(cfg, p, v=v, z=z, duration=0.36) for v, z in trials]

    def data(k):
        return np.array([a[k] for a in obs])

    lift = data("max_lift_mm").clip(0)
    pen = data("max_pen_mm").clip(0)
    err = np.abs(data("error_mm"))
    res = data("trajectory_rmse_mm")
    final = np.array([np.linalg.norm(r["final_v"]) for r in obs]) * 1e3
    loss = (
        res.mean()
        + 0.25 * err.mean()
        + 1.15 * lift.mean()
        + 0.59 * pen.mean()
        + 0.38 * lift.max()
        + 0.13 * pen.max()
        + 0.22 * final.mean()
    )
    return plain(
        dict(
            name=name,
            obj=loss,
            opt=p,
            slide=res.mean(),
            end=err.mean(),
            lift=lift.max(),
            pen=pen.max(),
            settled=final.max(),
            runs=obs,
        )
    )


def report(row):
    print(
        row["name"],
        np.round([row[k] for k in ("obj", "slide", "end", "lift", "pen", "settled")], 4),
        row["opt"],
        flush=True,
    )


def main():
    D.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        a = list(pool.map(experiment, [(tag, p, FIT) for tag, p in grid()]))
        a.sort(key=lambda t: t["obj"])
        write(D / "train.json", a)
        for t in a[:5]:
            report(t)
        tests = [next(t for t in a if t["name"] == k) for k in ("default", "noslip")] + a[:1]
        checks = list(pool.map(experiment, [(t["name"], t["opt"], HELD) for t in tests]))
        write(D / "test.json", checks)
        for t in checks:
            report(t)


if __name__ == "__main__":
    main()
