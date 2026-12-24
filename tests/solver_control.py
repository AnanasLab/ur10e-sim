"""Robustness for variable initial clearance, sliding and passive support after settling."""

from tests.contact_grid import *
from tests.benchmark import target


def test(engine):
    ref = read(RESULT / "contact-held.json")
    with Env(Config(engine=engine, hz=240)) as env:
        runs = [simulate(env, *s) for s in ref["cases"]]
    values = np.asarray([u["rmse"] for u in runs])
    print(engine, "unilateral RMSE", len(values), values.mean(), values.max())
    write(
        RESULT / ("unilateral-" + engine + ".json"),
        dict(trials=runs, mean=float(values.mean()), worst=float(values.max())),
    )


if __name__ == "__main__":
    test(sys.argv[1])
