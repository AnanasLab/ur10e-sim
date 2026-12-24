"""Evaluate clock offsets on different games. Keep original nearest-stamp pairs unchanged."""

from tools.side_phase import *
from tools.wires import phase


def run(tag, k):
    folder = R / tag
    base = read(folder / (k + ".json"))
    shift = phase(k)
    js = np.array(base["plan_index"])
    diag = []
    for frame in base["estimates"]:
        a = frame["capture"]
        q = a + shift * 0.001 * base["rate"]
        original = frame["cost_capture"]
        # Keep every distinct acquisition, including the partially visible ones.
        cost = np.interp(q, js, frame["sweep"])
        diag.append(
            dict(
                i=frame["i"],
                before=original,
                after=cost,
                forecast=q,
                fit=frame["fit"],
                nominal=frame["cost_nominal"],
            )
        )
    g = Game(tag)
    seq = read(RESULT / "motion" / tag / "sequence.json")["rows"]
    corrected = [g.nearest(row["video_s"] - 0.001 * shift, k) for row in seq]
    # Through the identical target poses: only the reference selection changes.
    tmpls = list(templates(tag, k, [round(row["idx"]) for row in seq]))
    photos = g.frames(k, [s["frame"] for s in corrected])
    times = []
    tiles = []
    labels = []
    for m, row, cap in zip(tmpls, seq, corrected):
        i = row["i"]
        a = img(RESULT / "motion" / tag / "real" / f"{i:02d}" / (k + ".png"))
        b = photos[cap["frame"]].copy()
        put(folder / "alternative" / f"{i:02d}" / (k + ".png"), b)
        x = errors(a, [m])[0]
        y = errors(b, [m])[0]
        times.append(dict(i=i, orig=row["shots"][k], alternative=cap, orig_cost=x, alternative_cost=y))
        if i in (0, 5, 10, 15):
            for rgb, c, cn in ((a, x, "stamp"), (b, y, "offset")):
                rgb[m[1]] = (18, 233, 169)
                tiles.append(rgb[:288])
                labels.append(f"{i} {cn} {c:.2f} px")
    montage(tiles, labels, folder / (k + "-test.jpg"), 2, 188, 425)
    stat = dict(id=tag, k=k, train="002259", lag_ms=-shift, acquisition=diag, comparison=times)
    for name, q, vs in [
        ("acq", diag, ("before", "after")),
        ("obs", times, ("orig_cost", "alternative_cost")),
    ]:
        y = np.array([[r[n] for n in vs] for r in q])
        stat[name + "_means"] = y.mean(0)
        stat[name + "_wins"] = int(np.sum(y[:, 0] > y[:, 1]))
    write(folder / (k + "-test.json"), plain(stat))
    print(
        tag,
        k,
        round(-shift, 1),
        len(diag),
        np.round(stat["acq_means"], 2),
        stat["acq_wins"],
        np.round(stat["obs_means"], 2),
        stat["obs_wins"],
        flush=True,
    )
    return {n: q for n, q in stat.items() if n not in ("acquisition", "comparison")}


if __name__ == "__main__":
    write(R / "tested.json", plain([run(tag, k) for tag in S for k in ("right", "left")]))
