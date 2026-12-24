"""Black-box sensor alignment and independently moving body test in public Env."""

from sorbonne import *
from tools.plate import *
from sorbonne.cycles import plain
from tests.benchmark import equal, mem, state, EPS_POS, EPS_VEL
import sys, time, gc, hashlib

D = RESULT / "sensors"


def diff(a, b):
    return float(cv.norm(a, b, cv.NORM_L1) / a.size)


def measure(a, b0, b, c0, c, crop=None):
    if crop is not None:
        a, b0, b, c0, c = [v[crop] for v in [a, b0, b, c0, c]]
    mask = np.max(cv.absdiff(a, b), axis=-1) > 45
    if mask.sum() < 150:
        return dict(area=int(mask.sum()), ok=False)
    A, B0, B, C0, C = [cv.GaussianBlur(v, (5, 5), 1.2)[mask] for v in [a, b0, b, c0, c]]
    ab = diff(A, B)
    # Compare initial frames with the settled view in both directions.
    return dict(
        area=int(mask.sum()),
        separation=ab,
        first_B=diff(B0, B),
        first_A=diff(C0, C),
        settled_A=diff(A, C),
        ratio_B=diff(B0, B) / ab,
        ratio_A=diff(C0, C) / ab,
        ok=bool(ab > 15 and max(diff(B0, B), diff(C0, C)) < ab * 0.48),
    )


def ball(a, k, i, dist=True):
    points = i["objects"]["fall"]["pose"][:3, 3]
    H = i["cameras"][k]["T"]
    p = project(k, I, points, dist, H)
    K = np.array(RIG[k]["K"])
    depth = H[:3, 2] @ (points - H[:3, 3])
    rad = K[0, 0] * 0.036 / depth
    x, y = p
    u0 = max(0, int(x - 2.2 * rad))
    v0 = max(0, int(y - 2.2 * rad))
    patch = a[v0 : int(y + 2.2 * rad), u0 : int(x + 2.2 * rad)].astype("f")
    confidence = patch[..., 1] - np.maximum(patch[..., 0], patch[..., 2])
    if not confidence.size or confidence.max() < 18:
        return dict(found=False, uv=p)
    mask = np.uint8(confidence > max(14.0, 0.28 * np.percentile(confidence, 97)))
    n, lab, cc, centers = cv.connectedComponentsWithStats(mask)
    j = 1 + int(np.argmax(cc[1:, -1]))
    area = cc[j, -1] / (np.pi * rad**2)
    if area < 0.16:
        return dict(found=False, uv=p, area=area)
    got = np.array(centers[j]) + [u0, v0]
    return dict(found=True, uv=p, center=got, px=np.linalg.norm(got - p), area=area, r=rad)


def score_balls(balls, source):
    """Compare detected centres to current and previous poses on actual motion."""
    scores = {}
    for k in C:
        cur = [frame[k][source] for frame in balls.values()]
        errors = [q["px"] for q in cur if q["found"]]
        gap = []
        previous = []
        for a, b in zip(cur, cur[1:]):
            if not (a["found"] and b["found"]) or np.linalg.norm(np.subtract(a["uv"], b["uv"])) < 4:
                continue
            gap.append(b["px"])
            previous.append(float(np.linalg.norm(np.subtract(b["center"], a["uv"]))))
        n = len(errors)
        scores[k] = dict(
            n=n,
            max_px=max(errors, default=None),
            mae_px=float(np.mean(errors)) if n else None,
            changed=len(gap),
            aligned_px=float(np.mean(gap)) if gap else None,
            lagged_px=float(np.mean(previous)) if previous else None,
            ok=bool(
                n == 6
                and len(gap) == 3
                and np.mean(gap) < 0.48 * np.mean(previous)
                and np.mean(errors) < 5.0
            ),
        )
    return scores


def test(engine, mode, force=False):
    d = D / engine / mode
    if (d / "check.json").exists() and not force:
        return
    d.mkdir(exist_ok=True, parents=True)
    loc = B0[:3, 3] + B0[:3, :3] @ np.array([0.093, 0.014, 0.190])
    cfg = Config(engine=engine, chess=True, quality=mode, seed=220, led=False)
    check = dict(before=mem())
    trac = []
    balls = {}
    timestamps = []
    kept = []
    with Env(cfg) as e:
        o, i = e.reset(options={"objects": [sphere("fall", loc, 0.036, color=[0.003, 0.94, 0.002])]})
        full = set(C) if mode != "off" else set()
        for f in range(6):
            if f:
                o, _, _, _, i = e.step()
            assert set(o["rgb"]) == full
            assert o["tick"] == 16 * f and o["frame_id"] == f and o["time_s"] == f / 15
            assert all(st["tick"] == o["tick"] for st in o["frames"].values())
            trac.append(state(i))
            raw = e.render(raw=True)
            source = e.render(raw="native")
            div = 2 if mode in ("draft", "mj-low", "rtx-low", "rtx-live") else 1
            assert set(source) == full
            if not f:
                check["native_shape"] = {k: list(a.shape) for k, a in source.items()}
            for k, a in source.items():
                w, h = RIG[k]["size"]
                assert a.shape == (h // div, w // div, 3) and a.dtype == np.uint8
                enlarged = cv.resize(a, (w, h), interpolation=cv.INTER_LINEAR) if div == 2 else a
                # Four-channel SIMD and three-channel paths may round by one.
                assert cv.norm(enlarged, raw[k], cv.NORM_INF) <= 1
            assert e.time == f / 15 and e.state()["tick"] == f * 16
            assert all(e.render(k)[k] is o["rgb"][k] for k in full)
            if not f:
                kept = [
                    (v, hashlib.sha256(v.tobytes()).digest())
                    for v in [*o["rgb"].values(), *raw.values(), *source.values()]
                ]
            balls[f] = {}
            for k in sorted(full):
                a = o["rgb"][k]
                entry = dict(rgb=ball(a, k, i), raw=ball(raw[k], k, i, False))
                balls[f][k] = entry
                put(d / "ball" / f"{k}-{f}.jpg", a, 97)
            timestamps.append(
                dict(
                    t=e.time,
                    solver_time=i["solver_time"],
                    z=float(i["objects"]["fall"]["pose"][2, 3]),
                    contacts=len(i["contacts"]),
                )
            )
        check.update(timestamps=timestamps, ball=balls)
        assert timestamps[0]["z"] - timestamps[-1]["z"] > 0.14
        assert any("fall" in [p["a"], p["b"]] for p in i["contacts"])
        np.save(d / "trace.npy", np.asarray(trac))
        err = equal(trac, np.load(d.parent / "off/trace.npy"))
        assert err["pose_max"] < EPS_POS and err["velocity_max"] < EPS_VEL, err
        check["physics"] = err
        write(d / "ball.json", plain(check))
        if mode != "off":
            check["ball_score"] = score_balls(balls, "rgb")
            check["raw_ball_score"] = score_balls(balls, "raw")
            print(engine, mode, "fall", check["ball_score"], flush=True)
            # Robot moves but remains clear of the board. All four sensor poses are
            # independently perturbed, including the two otherwise fixed side cameras.
            o, i = e.reset()
            frame = [o["rgb"]]
            offset = mat(q=R.from_rotvec([0.051, -0.071, 0.009]).as_quat())
            names = {k: offset for k in C}
            cmds = [
                None,
                {"q": Q0 + [0.065, 0, 0, 0, 0, 0], "pre": 202, "cameras": names},
                None,
                None,
                {"q": Q0, "pre": 0, "cameras": {k: I for k in C}},
                None,
                None,
                {"pre": 205},
                None,
                None,
                {"pre": 0},
                None,
                None,
            ]
            for f, cmd in enumerate(cmds, 1):
                o, _, _, _, i = e.step(cmd)
                frame.append(o["rgb"])
                assert i["contacts"] and o["frame_id"] == f
                if f in (2, 4, 5, 7, 8, 10):
                    for k in C:
                        put(d / "jump" / f"{k}-{f}.jpg", o["rgb"][k], 96)
            check["jump"] = {k: measure(*[frame[j][k] for j in [1, 2, 4, 5, 7]]) for k in C}
            check["grip"] = measure(
                *[frame[j]["wrist"] for j in [7, 8, 10, 11, 13]], crop=np.s_[516:, 220:1060]
            )
            check["green"] = {
                k: dict(
                    min_mean=float(min(v[k].mean() for v in frame)),
                    min_std=float(min(v[k].std() for v in frame)),
                    max_clip=float(max(np.mean(np.all(v[k] > 248, 2)) for v in frame)),
                )
                for k in C
            }
            print("lag", engine, mode, check["jump"], check["grip"], flush=True)
            check["allocated"] = mem()
            current = e.state()
            tr = state(e.diagnostics())
            e.configure_render("off")
            assert not e.render() and e.time == current["tick"] / 240
            e.step()
            e.restore(current)
            assert equal(tr, state(e.diagnostics()))["pose_max"] < EPS_POS
            check["off"] = mem()
    check["immutable_after_close"] = all(
        not v.flags.writeable and hashlib.sha256(v.tobytes()).digest() == h for v, h in kept
    )
    assert check["immutable_after_close"]
    gc.collect()
    check["after"] = mem()
    assert not check["after"]["children"]
    if mode != "off":
        check["usable"] = bool(
            all(q["ok"] for q in check["jump"].values())
            and check["grip"]["ok"]
            and all(
                20 < v["min_mean"] and 12 < v["min_std"] and v["max_clip"] < 0.35
                for v in check["green"].values()
            )
        )
        check["usable"] &= all(
            s["ok"] for key in ("ball_score", "raw_ball_score") for s in check[key].values()
        )
        if not check["usable"]:
            write(d / "failed.json", plain(check))
        assert check["usable"], f"Failed temporal or contrast check. See {d}/failed.json"
    write(d / "check.json", plain(check))
    print("ok", engine, mode)


if __name__ == "__main__":
    test(sys.argv[1], sys.argv[2], "--force" in sys.argv)
