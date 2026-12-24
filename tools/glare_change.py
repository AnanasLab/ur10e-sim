"""Photometric motion on identical board support between held camera poses.

The fixed lacquer control cannot move a highlight in board space when the
observable set is identical. A moving-camera renderer must beat it to recover
view dependence, even if its overall mean happens to be accurate.
"""

from tools.specular import *


def rows_delta(px, ok, raw, j, k):
    jointly_visible = ok[j] & ok[k]
    lhs, _ = summarize(px[j], jointly_visible, raw[j])
    rhs, _ = summarize(px[k], jointly_visible, raw[k])
    return rhs - lhs, lhs[:, 9]


def estimate(real, sim, select):
    x = real[select]
    y = sim[select]
    d = np.linalg.norm(x[:, :2] - y[:, :2], axis=1)
    movement = np.linalg.norm(x[:, :2], axis=1)
    r = np.linalg.norm(y[:, :2], axis=1)
    dot = np.sum(x[:, :2] * y[:, :2], axis=1)
    return dict(
        n=len(x),
        err_mm=stats(d),
        step_mm=stats(movement),
        sim_step_mm=stats(r),
        better_than_fixed=int(np.sum(d < movement)),
        same_direction=int(np.sum(dot > 0.0)),
        fraction_projected=float(dot.sum() / (np.sum(movement**2) + 1.0e-12)),
        width_delta_mae_mm=np.abs(y[:, 4:6] - x[:, 4:6]).mean(0).tolist(),
        amplitude_delta_mae=float(np.abs(y[:, 8] - x[:, 8]).mean()),
    )


def run():
    px, ok = maps()
    measured = sample(px, "real")
    modes = read(D / "metric.json")["modes"]
    held = np.flatnonzero(hold)
    p = np.asarray([[f["t"], f["q1_deg"]] for f in frames])
    inputs = {"fixed": None}
    for mode in modes:
        lut = np.asarray(read(D / (mode + "-response.json")), "u1")
        inputs[mode] = cv.LUT(sample(px, mode), lut[None])
    allstats = {}
    rows = []
    for gap in (1, 6, 12, 24, 48, 72):
        j = held[:-gap]
        k = held[gap:]
        real, visible = rows_delta(px, ok, measured, j, k)
        times = p[k, 0] - p[j, 0]
        degrees = p[k, 1] - p[j, 1]
        assert np.min(visible) >= 32
        assert np.ptp(times) < 1.0e-4
        metrics = {}
        block = [
            dict(
                id0=int(j[i]),
                id1=int(k[i]),
                seconds=round(times[i], 4),
                q1_delta_deg=degrees[i],
                visible=int(visible[i]),
                real_dx_mm=real[i, 0],
                real_dy_mm=real[i, 1],
            )
            for i in range(len(j))
        ]
        for mode, images in inputs.items():
            sim = rows_delta(px, ok, images, j, k)[0] if images is not None else np.zeros_like(real)
            ix = np.ones(len(j), bool)
            by_rot = {"total": estimate(real, sim, ix)}
            for name, subset in [
                ("under_0.25deg", np.abs(degrees) < 0.25),
                ("over_2deg", np.abs(degrees) >= 2.0),
            ]:
                if subset.sum() >= 5:
                    by_rot[name] = estimate(real, sim, subset)
            metrics[mode] = by_rot
            for i, b in enumerate(block):
                b[mode + "_dx_mm"] = sim[i, 0]
                b[mode + "_dy_mm"] = sim[i, 1]
                b[mode + "_err_mm"] = np.linalg.norm(sim[i, :2] - real[i, :2])
        rows += block
        key = str(int(round(times[0])))
        allstats[key] = dict(
            min_visible=int(visible.min()), n=len(j), angle_deg=stats(np.abs(degrees)), modes=metrics
        )
        print(
            key,
            len(j),
            int(visible.min()),
            [(m, round(a["total"]["err_mm"]["mean"], 2)) for m, a in metrics.items()],
        )
    write(
        D / "displacement.json",
        dict(
            units="mm on board, shared visible dark squares; elapsed seconds on original recording",
            partition="held-out second half only; pairs overlap and are not statistically independent",
            intervals=allstats,
        ),
    )
    with open(D / "displacement.csv", "w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    run()
