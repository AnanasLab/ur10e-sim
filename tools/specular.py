"""Moving-camera photometry, on the separate folded board. No 8x8 hold-out frames."""

from tools.folded import *
from tools.grade import curve
from scipy.spatial import ConvexHull
import warnings

frames = read(D / "frames.json")["rows"]
hold = np.array([p["held"] for p in frames], bool)
train = ~hold
assert hold.sum() == train.sum() == 123
# 3 x 3 positions ~9 mm apart, each estimated with 3 x 3 samples, >= 10 mm inside each square.
r, c, u, v, du, dv = np.mgrid[0:4, 0:8, -1:2, -1:2, -1:2, -1:2]
X = np.stack(
    [(c + 0.5) * gx + 0.009 * u + 0.0025 * du, (r + 0.5) * gy + 0.009 * v + 0.0025 * dv, 0 * r], -1
).reshape(288, 9, 3)
xy = X[:, 4, :2] * 1000
dark = ((r + c) % 2 == 0).reshape(288, 9)[:, 4]


def shapes():
    cfg = Config(robot=True, cameras=(K,), chess=False)
    for o in [*records(cfg, {}), *extras()]:
        name = o["owner"]
        if not (name == "pawn" or name.startswith(("left_", "right_", "robotiq"))):
            continue
        p = np.unique(o["data"][:, :3].round(5), axis=0).astype(float)
        if len(p) < 4:
            continue
        yield name, p[ConvexHull(p, qhull_options="QJ").vertices]


def maps():
    f = D / "samples.npz"
    if f.exists():
        a = np.load(f)
        return a["px"], a["ok"]
    blockers = list(shapes())
    points = []
    valid = []
    for i, fr in enumerate(frames):
        cam = np.array(fr["camera"])
        h = motion(i)[0]
        h["pawn"] = np.array(rows[i]["pawn"])
        mask = np.zeros((H, W), np.uint8)
        for name, x in blockers:
            a = project(K, h[name], x, True, cam, rig)
            cv.fillConvexPoly(mask, cv.convexHull(a.round().astype("i")), 1)
        m = project(K, B, X, True, cam, rig).astype("f")
        blocked = cv.remap(
            cv.dilate(mask, np.ones((9, 9), np.uint8)), m, None, cv.INTER_NEAREST, borderValue=1
        )
        points.append(m)
        valid.append(blocked.sum(1) <= 1)
    np.savez(f, px=points, ok=valid)
    return np.array(points), np.array(valid)


def sample(px, mode):
    f = D / ("colors-" + mode + ".npy")
    if f.exists() and (
        mode == "real"
        or f.stat().st_mtime > max(rawpath(mode, i).stat().st_mtime for i in range(len(frames)))
    ):
        return np.load(f)
    a = np.stack(
        [
            np.median(
                cv.remap(photo(i) if mode == "real" else optical(mode, i), m, None, cv.INTER_LINEAR),
                axis=1,
            )
            for i, m in enumerate(px)
        ]
    ).astype("u1")
    np.save(f, a)
    return a


def lut_fit(z, real, ok):
    # No per-frame matching. A single global curve for the entire 640x480 sequence, from 123 training poses.
    ix = train[:, None] & ok
    a = z[ix].astype(float)
    b = real[ix].astype(float)
    pick = np.arange(0, len(a), 9)
    lut = np.stack(
        [curve(a[pick, j], b[pick, j], np.full(len(pick), np.sqrt(50 / len(pick)))) for j in range(3)],
        axis=1,
    )
    return np.clip(lut.round(), 0, 255).astype("u1")


def summarize(px, valid, a, threshold=0.2):
    # A relative, finite-support measurement. It is not the physical lamp size or an unclipped FWHM.
    c = a[:, dark].astype(float) @ np.array([0.299, 0.587, 0.114])
    m = valid[:, dark]
    p = np.where(m, c, np.nan)
    lo, hi = np.nanpercentile(p, [12, 94], axis=1)[:, :, None]
    amp = hi - lo
    w = np.where(m, np.clip((c - lo) / np.maximum(amp, 1) - threshold, 0, 1 - threshold), 0.0)
    w /= np.maximum(1e-7, w.sum(1, keepdims=True))
    points = np.concatenate(
        [np.broadcast_to(xy[None, dark, :], (len(w), dark.sum(), 2)), px[:, dark, 4]], -1
    )
    avg = np.sum(w[:, :, None] * points, axis=1)
    width = 2.35482 * np.sqrt(np.sum(w[:, :, None] * (points - avg[:, None, :]) ** 2, axis=1))
    return np.column_stack([avg, width, amp, m.sum(1)]), np.where(
        m, (c - lo) / np.maximum(amp, 1), np.nan
    )


def stats(a):
    return dict(
        mean=float(np.mean(a)),
        median=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        std=float(np.std(a)),
        min=float(np.min(a)),
        max=float(np.max(a)),
    )


def summary(x, y, real, sim, ok, profile_real, profile_sim, ix):
    visible = ok & ix[:, None]
    visible_dark = visible & dark
    s = x[ix]
    e = y[ix]
    results = dict(
        n=int(ix.sum()),
        allpoints=int(visible.sum()),
        darkpoints=int(visible_dark.sum()),
        mae=float(np.abs(real[visible].astype(float) - sim[visible]).mean()),
        profile_mae=float(np.nanmean(abs(profile_real[ix] - profile_sim[ix]))),
    )
    for j, key in [(0, "board_mm"), (2, "image_px")]:
        u = s[:, j : j + 2]
        v = e[:, j : j + 2]
        results[key] = dict(
            center_error=stats(np.linalg.norm(u - v, axis=1)),
            center_bias=np.mean(v - u, axis=0).tolist(),
            center_corr=[
                float(np.corrcoef(u[:, k], v[:, k])[0, 1]) if np.std(v[:, k]) > 1e-7 else None
                for k in (0, 1)
            ],
            real_center_mean=u.mean(0).tolist(),
            real_center_range=np.ptp(u, axis=0).tolist(),
            sim_center_range=np.ptp(v, axis=0).tolist(),
            width_real=s[:, j + 4 : j + 6].mean(0).tolist(),
            width_sim=e[:, j + 4 : j + 6].mean(0).tolist(),
            width_mae=abs(s[:, j + 4 : j + 6] - e[:, j + 4 : j + 6]).mean(0).tolist(),
        )
    results["peak"] = dict(
        real=float(s[:, 8].mean()), sim=float(e[:, 8].mean()), mae=float(abs(s[:, 8] - e[:, 8]).mean())
    )
    return results


def assess(modes):
    px, ok = maps()
    real = sample(px, "real")
    x, rp = summarize(px, ok, real)
    print("dark visibility:", stats(x[:, 9]), "amplitude", stats(x[:, 8]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmedian(np.where((train[:, None] & ok)[:, :, None], real, np.nan), axis=0)
        mean = np.where(np.isfinite(mean), mean, np.median(real[train], axis=0))
    fixed = np.broadcast_to(mean[None], real.shape)
    fields = ["x_mm", "y_mm", "u_px", "v_px", "wx_mm", "wy_mm", "wu_px", "wv_px", "peak", "n_dark"]
    labels = ["i", "frame", "t", "held", "q1_deg", "phase", "cell", "carrying", "tag_error"]
    out = [
        {**{k: f[k] for k in labels}, **{"real_" + k: float(v) for k, v in zip(fields, x[i])}}
        for i, f in enumerate(frames)
    ]
    complete = {}
    for mode in ["fixed", *modes]:
        if mode == "fixed":
            raw = sim = fixed
        else:
            raw = sample(px, mode)
            lut = lut_fit(raw, real, ok)
            write(D / (mode + "-response.json"), lut.tolist())
            sim = cv.LUT(raw, lut[None])
        y, sp = summarize(px, ok, sim)
        assert np.isfinite(y).all()
        sy, op = summarize(px, ok, raw)
        scores = {}
        for tag, ix in [("train", train), ("test", hold)]:
            scores[tag] = summary(x, y, real, sim, ok, rp, sp, ix)
            scores[tag + "_before_curve"] = summary(x, sy, real, raw, ok, rp, op, ix)
        for i, row in enumerate(out):
            row.update({mode + "_" + k: float(v) for k, v in zip(fields, y[i])})
            valid = ok[i]
            row[mode + "_board_rgb_mae"] = float(
                np.abs(real[i, valid].astype(float) - sim[i, valid]).mean()
            )
            row[mode + "_center_error_px"] = float(np.linalg.norm(x[i, 2:4] - y[i, 2:4]))
        scores["robustness"] = {}
        for cut in [0.1, 0.2, 0.3, 0.4]:
            u, _ = summarize(px, ok, real, cut)
            v, _ = summarize(px, ok, sim, cut)
            scores["robustness"][str(cut)] = dict(
                error_mm=float(np.mean(np.linalg.norm((u - v)[hold, :2], axis=1))),
                error_px=float(np.mean(np.linalg.norm((u - v)[hold, 2:4], axis=1))),
                width_x_mm=float(abs((u - v)[hold, 4]).mean()),
            )
        complete[mode] = scores
        for partition in ("train", "test"):
            g = scores[partition]
            print(
                mode,
                partition,
                np.round(
                    [
                        g["mae"],
                        g["profile_mae"],
                        g["image_px"]["center_error"]["mean"],
                        g["board_mm"]["center_error"]["mean"],
                        *g["board_mm"]["width_mae"],
                        *g["peak"].values(),
                    ],
                    3,
                ),
            )
    write(
        D / "metric.json",
        dict(
            scores=complete,
            valid_pixels="3x3 offsets around nine centers per cell, 9mm pitch, projected pawn + gripper occlusion + 4px; same exclusion all renderers",
            centroid="dark cells, luma Rec601, weight clip((Y-p12)/(p94-p12)-0.20,0,.8) per frame, width 2.35482 sigma clipped to visible board",
            training="poses.csv held_out=False only, response shared by 246 frames; fixed=median real profile by board position on train, reprojected each pose",
            modes=modes,
        ),
    )
    with open(D / "highlight.csv", "w") as f:
        csvout = csv.DictWriter(f, fieldnames=out[0].keys())
        csvout.writeheader()
        csvout.writerows(out)


if __name__ == "__main__":
    assess(sys.argv[1:] or ["rtx", "soft", "sh3"])
