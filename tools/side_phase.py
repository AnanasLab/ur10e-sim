"""Visible gripper timing given a fixed trajectory. No image shift or exposure retouching."""

from tools.masks import *
from tools.capture import Game
from tools.wires import getP
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

R = RESULT / "side-phase"
S = ("002259", "003656", "001548", "212636")


def templates(tag, k, idx):
    # All moving links distal to the second wrist joint. Exclude accessories
    # fitted in this study from the independent pose diagnostic.
    p = Game(tag).plan()
    cfg = Config()
    rs = [
        r
        for r in records(cfg, {})
        if r["owner"]
        and r["owner"]
        not in (
            "base_link",
            "shoulder_link",
            "upper_arm_link",
            "forearm_link",
            "wrist_1_link",
            "wrist_2_link",
        )
        and "Harness" not in r["path"]
    ]
    for j in idx:
        l = last(fk(p["q"][int(j)], p["pre"]))
        q = dict(links=l, specs={}, cams=cameras(l))
        tags, _, _ = mask(q, rs, k)
        w = np.uint8(tags > 0)
        edge = w - cv.erode(w, np.ones((3, 3), "u1"))
        v, u = np.nonzero(edge)
        keep = v > 3
        v, u = v[keep], u[keep]
        yield j, (v, u), w


def errors(rgb, tmpls):
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    edges = cv.Canny(cv.GaussianBlur(gray, (3, 3), 0.75), 24, 68)
    d = np.minimum(cv.distanceTransform(255 - edges, cv.DIST_L2, 5), 10.0)
    return np.array([np.mean(d[idx]) if len(idx[0]) > 18 else 99.0 for j, idx, x in tmpls])


def measure(tag, k):
    src = RESULT / "motion" / tag
    seq = read(src / "sequence.json")
    rate = seq["rate"]
    js = np.arange(20, 216, 2)
    models = list(templates(tag, k, js))
    estimates = []
    frames = []
    last = -1
    for row in seq["rows"]:
        i = row["i"]
        shot = row["shots"][k]
        if shot["frame"] == last:
            continue
        last = shot["frame"]
        rgb = img(src / "real" / f"{i:02d}" / (k + ".png"))
        cost = errors(rgb, models)
        j = row["idx"] + rate * (shot["error_ms"] * 0.001)
        short = gaussian_filter1d(cost, 0.65)
        window = abs(js - j) < rate * 0.300
        a = np.argmin(np.where(window, short, np.inf))
        b = np.argmin(abs(js - j))
        c = np.argmin(abs(js - row["idx"]))
        valid = short[a] < 5 and abs(js[a] - j) < 0.285 * rate and js[0] < js[a] < js[-1]
        estimates.append(
            dict(
                i=i,
                valid=bool(valid),
                frame=last,
                nominal=row["idx"],
                capture=j,
                fit=js[a],
                dt_ms=1.0e3 * (js[a] - j) / rate,
                cost_fit=cost[a],
                cost_capture=cost[b],
                cost_nominal=cost[c],
                sweep=cost,
            )
        )
        data = rgb.copy()
        for ix, col in ((b, (240, 94, 71)), (a, (12, 244, 170))):
            data[models[ix][1]] = col
        frames.append((data[:285], f"{i}  {(js[a] - j) / rate * 1000:.0f} ms"))
    name = R / tag
    montage([x[0] for x in frames], [x[1] for x in frames], name / (k + ".jpg"), 3, 188, 425)
    y = [e for e in estimates if e["valid"]]
    if y:
        offsets = [e["dt_ms"] for e in y]
        s = {n: np.median([e[n] for e in y]) for n in ("cost_fit", "cost_nominal", "cost_capture")}
        s.update(
            offset_ms=np.median(offsets), mad_ms=np.median(abs(np.array(offsets) - np.median(offsets)))
        )
        print(
            tag,
            k,
            len(estimates),
            len(y),
            np.round(offsets, 1).tolist(),
            np.round(list(s.values()), 2),
            flush=True,
        )
    else:
        s = {}
    write(
        name / (k + ".json"),
        plain(dict(tag=tag, k=k, estimates=estimates, rate=rate, plan_index=js, summary=s)),
    )


if __name__ == "__main__":
    for t in sys.argv[1:] or S:
        for k in ("right", "left"):
            measure(t, k)
