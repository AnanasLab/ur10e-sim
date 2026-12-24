"""Paired translucency controls including zero-opacity and opaque controls."""

from tools.rtx_panels import *
import tools.rtx_panels as driver

DIRECTORY = DEST / "sheet"
driver.HOME = DIRECTORY


def candidates():
    p = light()
    yield "current", dict(p, sheet_shader={})
    for i, opacity in enumerate(
        [0.001, 0.029, 0.08, 0.15, 0.25, 0.37, 0.45, 0.52, 0.62, 0.75, 0.9, 1.0]
    ):
        for key in ["short", "frost", "both"]:
            fields = {
                v: [opacity, 0.23, [0.41, 0.49, 0.58], 0.46]
                for v in (["short", "frost"] if key == "both" else [key])
            }
            yield f"{key}-{i}", dict(p, sheet_shader=fields)
    for i, x in enumerate(qmc.Halton(11, seed=22049).random(50).tolist()):
        short = [
            0.09 + 0.68 * x[0],
            0.07 + 0.45 * x[1],
            (np.array([0.50, 0.57, 0.67]) * (0.55 + 0.86 * x[2])).tolist(),
            0.17 + 0.77 * x[3],
        ]
        frost = [
            0.09 + 0.68 * x[4],
            0.07 + 0.49 * x[5],
            (np.array([0.50, 0.57, 0.67]) * (0.56 + 0.86 * x[6])).tolist(),
            0.17 + 0.77 * x[7],
        ]
        glass = [0.016 + 0.12 * x[8], 0.032, [0.87, 0.90, 0.96], 0.78]
        yield (
            f"v{i:03d}",
            dict(
                p,
                sheet_shader=dict(
                    short=short, frost=frost, **({"glass": glass} if x[9] > 0.52 else {})
                ),
                glass=0.025 + 0.045 * x[10],
            ),
        )


def run():
    recipes = list(candidates())
    a = driver.select(recipes, "first", 6)
    best = a[:4] + [min(a, key=lambda x: x["avg"][k]) for k in ("dev", "walls", "center")]
    short = dict(
        [(v["name"], v["p"]) for v in best] + [recipes[0], recipes[3], recipes[15], recipes[24]]
    )
    b = driver.select(list(short.items()), "steady", 16, True)
    c = driver.select(list(short.items()), "limited", 12, True, 10, 3)


if __name__ == "__main__":
    run()
