"""Passive two-view timestamp registration for the logged first descent.
Read recorded pixels and known joint samples only. No robot interface or trajectory generation."""

from tools.scenarios import *
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
import sys

MOTION = RESULT / "motion"
grid = np.array([[i * 0.04423, j * 0.04454, 0.0] for j in (-1, 0, 1) for i in range(-3, 4)], float)


def init_grid(a, p):
    z = cv.cornerSubPix(
        a, p.astype("f").reshape(-1, 1, 2).copy(), (9, 9), (-1, -1), (3, 35, 0.005)
    ).reshape(-1, 2)
    return z


def norm(a):
    return np.linalg.norm(a, axis=-1)


def view(q, k):
    poses = fk(q, 192)
    return poses[RIG[k]["parent"]] @ np.array(RIG[k]["T_parent_optical"])


def coords(q, k, B, T=None):
    if T is None:
        T = view(q, k)
    return np.stack([project(k, B, grid, T=u) for u in T])


def track(g, B, k, start, end, q, dst):
    tracked = []
    seen = []
    imgs = []
    frames = g.recorded[k]
    ts = frames[:, 0] - g.time0
    use = (ts > start - 0.55) & (ts <= end - 0.20)
    pick = frames[use, 1].astype(int)
    original = np.linalg.inv(RIG[k]["T_reference"]) @ np.array(SCENE["cams"][k][0])
    projections = coords(None, k, B, view(q[:247], k) @ original)
    shots = g.frames(k, pick[:])
    for fi, v in zip(pick, frames[use]):
        a = cv.cvtColor(shots[fi], cv.COLOR_RGB2GRAY)
        if not tracked:
            z = init_grid(a, projections[0])
            ok = norm(z - projections[0]) < 6
            init = z.copy()
        else:
            nxt, r, err = cv.calcOpticalFlowPyrLK(
                prior, a, z, None, winSize=(23, 23), maxLevel=2, criteria=(3, 25, 0.03)
            )
            rev, s, _ = cv.calcOpticalFlowPyrLK(
                a, prior, nxt, None, winSize=(23, 23), maxLevel=2, criteria=(3, 25, 0.03)
            )
            use = (
                r[:, 0].astype(bool) & s[:, 0].astype(bool) & (norm(rev - z) < 2.5) & (err[:, 0] < 47.0)
            )
            ok &= use
            z = nxt
        prior = a
        # Differential tracking removes static annotation offsets in the clock fit.
        pred = projections - projections[0] + init
        if ok.sum() >= 5:
            dif = norm(z[None] - pred)[:, ok]
            idx = int(np.median(dif, axis=1).argmin())
            close = norm(z - pred[idx]) < 9
            best = close & ok
            if best.sum() >= 5:
                loss = np.median(dif[idx])
                idx2 = idx
                if 1 <= idx < len(q) - 1 and idx < len(pred) - 1:
                    v2 = (pred[idx + 1] - pred[idx - 1])[best] * 0.5
                    offset = np.sum((z - pred[idx])[best] * v2) / max(0.00001, np.sum(v2 * v2))
                    idx2 += float(np.clip(offset, -1, 1))
                loc = norm(z - projections[idx])[best]
                tracked.append(
                    dict(
                        fi=int(fi),
                        mono=v[0],
                        t=v[0] - g.time0,
                        n=int(best.sum()),
                        idx=idx2,
                        error=loss,
                        static_offset=np.median(loc),
                        good=best,
                        z=z.copy(),
                    )
                )
                if len(tracked) % 6 == 1:
                    im = shots[fi].copy()
                    for i, (x, y) in enumerate(z):
                        if best[i]:
                            cv.circle(im, (int(x), int(y)), 5, (24, 250, 42), 2)
                    for x, y in projections[idx]:
                        cv.circle(im, (int(x), int(y)), 2, (243, 12, 240), -1)
                    imgs.append(im)
                    seen.append(f"{fi} ({idx2:.1f}) {best.sum()}")
        if not tracked:
            raise RuntimeError("No valid initial grid")
    montage(imgs, seen, dst / (k + ".jpg"), 4, 166, 296)
    write(dst / (k + ".json"), plain(tracked))
    return tracked


def fit_motion(v, q):
    # The middleware journal gives a motion phase, not servo samples.
    d = np.array([[r["t"], r["idx"]] for r in v if 44 < r["idx"] < 192])
    assert len(d) >= 10
    x = d[:, 0] - d[0, 0]
    y = d[:, 1]
    f = least_squares(lambda a: a[0] + a[1] * x - y, [y[0], 125], loss="soft_l1", f_scale=2.0)
    a, b = f.x
    return dict(
        speed_idx_s=b,
        start_s=d[0, 0] - a / b,
        error_rmse_idx=float(np.mean(f.fun**2) ** 0.5),
        p95_idx=float(np.percentile(abs(f.fun), 95)),
        n=len(d),
        valid=d[[0, -1]].tolist(),
    )


def residuals(data, B, k, q, u):
    samples = np.array([v["idx"] for v in data])
    ss = np.array([v["t"] for v in data])
    idx = (ss - u["start_s"]) * u["speed_idx_s"]
    mask = (idx > 46) & (idx < 179)
    T = view(CubicSpline(np.arange(len(q)), q)(idx[mask]), k)
    out = {}
    base = T[0]
    ref = np.array(RIG[k]["T_reference"])
    poses = {"original": SCENE["cams"][k][0]}
    if k == "wrist":
        poses.update(near=read(RESULT / "mount.json")["alternative"])
    if (ART / "extrinsics.json").is_file():
        poses.update(registered=read(ART / "extrinsics.json")[k])
    for name, H in poses.items():
        T1 = T @ np.linalg.inv(ref) @ np.array(H)
        p = coords(None, k, B, T1)
        dn = np.array([v["z"] for v in data])[mask] - p
        sel = np.array([v["good"] for v in data])[mask]
        err = norm(dn[sel])
        out[name] = dict(
            median=np.median(err),
            p95=np.percentile(err, 95),
            mae=err.mean(),
            n=len(err),
            bias=dn[sel].mean(0),
        )
    return dict(
        **out,
        timing_ms=np.percentile(abs(idx - samples)[mask] * 1000 / u["speed_idx_s"], [50, 95]),
        frames=int(mask.sum()),
    )


def register(id, reset=False):
    g = Game(id)
    p = case(id)
    dst = MOTION / id
    dst.mkdir(parents=True, exist_ok=True)
    edge = g.plan()
    q = np.array(edge["q"])
    B = np.array(p["placement"]["board"])
    start, end = [r["video_s"] for r in g.moves if r["event"] == "move"][:2]
    allv = {}
    tfs = {}
    for k in ["shoulder_down", "wrist"]:
        stored = dst / (k + ".json")
        v = read(stored) if not reset and stored.is_file() else track(g, B, k, start, end, q, dst)
        allv[k] = v
        print(
            k,
            "n",
            len(v),
            "tracking",
            np.round([[x["t"] - start, x["idx"], x["n"], x["error"]] for x in v[::5]], 2).tolist(),
        )
        tfs[k] = fit_motion(v, q)
        print(tfs[k])
    anchor = tfs["shoulder_down"]
    scores = {k: residuals(v, B, k, q, anchor) for k, v in allv.items()}
    sep = {k: residuals(v, B, k, q, tfs[k]) for k, v in allv.items()}
    print(
        "view-specific errors",
        np.round(
            [[v["original"]["mae"], v.get("registered", v["original"])["mae"]] for v in sep.values()], 3
        ),
    )
    print(
        "motion check",
        np.round(
            [
                [v["original"]["mae"], v.get("registered", v["original"])["mae"]]
                for v in scores.values()
            ],
            3,
        ),
    )
    write(
        dst / "motion.json",
        plain(
            dict(
                registration=tfs,
                check=scores,
                independent_camera_times=sep,
                phase_s=[start, end],
                plan_dt=edge["dt"],
                method="Shoulder, differential displacement of 21 grid crossings, robust slope on samples 44..192. Wrist is an independent reprojection test.",
            )
        ),
    )
    return g, p, anchor


def generate(id, reset=False):
    g, p, fit = register(id, reset)
    dst = MOTION / id
    edge = g.plan()
    q = np.array(edge["q"])
    t0 = fit["start_s"]
    rate = fit["speed_idx_s"]
    x0 = max(45.0, min(64.0, 118.0 - rate * 0.5))
    targets = t0 + x0 / rate + np.arange(16) / 15.0
    idx = (targets - t0) * rate
    qinterp = CubicSpline(np.arange(len(q)), q)
    samples = qinterp(idx)
    rows = []
    for i, ts in enumerate(targets):
        v = {k: g.nearest(ts, k) for k in C}
        rows.append(
            dict(
                i=i,
                sim_s=i / 15.0,
                video_s=ts,
                idx=idx[i],
                q=samples[i],
                pre=edge["pre"],
                shots=v,
                span_ms=1000 * np.ptp([r["t"] for r in v.values()]),
            )
        )
    for k in C:
        rgb = g.frames(k, [v["shots"][k]["frame"] for v in rows])
        for i, v in enumerate(rows):
            shot = v["shots"][k]
            put(dst / "real" / f"{i:02d}" / (k + ".jpg"), rgb[shot["frame"]], 98)
            # Save the lossless reference for metrics. Browsing uses web formats only.
            put(dst / "real" / f"{i:02d}" / (k + ".png"), rgb[shot["frame"]])
        print(k, "frame count", len(rgb), np.round([v["shots"][k]["error_ms"] for v in rows], 1))
    write(
        dst / "sequence.json",
        plain(
            dict(
                id=id,
                rows=rows,
                pose_source="001.plan edge 0, closed-loop timing inferred from shoulder only",
                dt=1 / 15.0,
                rate=rate,
                plan=str(g.run / "001.plan"),
            )
        ),
    )


if __name__ == "__main__":
    for id in sys.argv[1:] or ["002259"]:
        generate(id)
