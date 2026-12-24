"""Final fit of the angular shape and surface response, retaining both training views."""

from tools.brdf_render import *
import tools.brdf_render as driver


def finalize():
    old = read(Q / "selection.json")["ranked"]

    def choices():
        use = [
            next(r for r in old if r["name"] == n)
            for n in ["fit-62", "6.0_4", "rectangle_4", "6.0_2", "10.0_4"]
        ]
        for r in use:
            yield r["name"], r["p"]
        for j, t in enumerate(qmc.Halton(11, seed=82239).random(144)):
            q = deepcopy(use[j % len(use)]["p"])
            x = t.tolist()
            A = q["lights"][1]
            A[0] += (x[0] - 0.5) * 0.032
            A[1] += (x[1] - 0.5) * 0.062
            A[5] *= (1.03 if j % 5 in [0, 3] else 0.85) + 0.32 * x[2]
            q["rasterCoat"][1:] = [0.45 * x[3], 2.0 + 1.78 * x[4], -0.31 + 0.86 * x[5]]
            q["rasterLighting"][2] = 0.70 + 0.30 * x[6]
            q["rasterBoard"][3] *= 0.93 + 0.14 * x[7]
            q["rasterCoat"][0] *= 0.83 + 0.41 * x[8]
            q["rasterSecondary"][0] += (x[9] - 0.5) * 0.07
            q["rough"] += 0.014 * (x[10] - 0.5)
            yield "ref-%03d" % j, q

    dest = Q / "fine"
    dest.mkdir(exist_ok=True)
    driver.candidates = choices
    driver.Q = dest
    driver.test()
    runs = read(dest / "selection.json")["ranked"]
    # Preserve the measured brightness swing, as well as position in the image.
    runs.sort(key=lambda t: t["score"] + 0.18 * t["peak"] + 0.8 * t["s8"])
    write(dest / "balanced.json", runs)
    print(
        [
            (a["name"], np.round([a[k] for k in ["score", "center_mm", "peak", "s8"]], 3))
            for a in runs[:3]
        ]
    )


if __name__ == "__main__":
    finalize()
