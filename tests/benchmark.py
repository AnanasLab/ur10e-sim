"""Whole step and CPU-ready camera times. No writes or timers from a GUI in measured loops."""

from sorbonne import *
from sorbonne.model import *
from sorbonne.cycles import plain
import sys, time, gc, subprocess, psutil, hashlib, os, csv
from time import perf_counter_ns as now
from collections import defaultdict

BENCH = RESULT / "bench"
EPS_POS = 2.0e-6
EPS_VEL = 2.0e-5
N = 15
RUNS = 3


def mem():
    p = psutil.Process()
    children = p.children(recursive=True)
    rss = 0
    fd = 0
    owned = []
    for o in [p, *children]:
        try:
            rss += o.memory_info().rss
            if o == p:
                fd = o.num_fds()
            if o != p:
                owned.append(o.pid)
        except psutil.NoSuchProcess:
            pass
    total = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        ).splitlines()[0]
    )
    return dict(rss_mib=rss / 2**20, main_fds=fd, children=owned, gpu_used_mib=total)


def dist(x):
    a = np.asarray(x, float)
    return dict(
        p50=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        mean=float(np.mean(a)),
        max=float(np.max(a)),
        min=float(np.min(a)),
    )


def target():
    c = read(RESULT / "cases/003656/case.json")
    assert c["led"]
    steps = read(RESULT / "motion/003656/sequence.json")["rows"]
    actions = [dict(q=r["q"], pre=r["pre"]) for r in steps]
    return dict(c["placement"], **actions[0]), actions[1:]


def state(info):
    return np.stack(
        [np.r_[o["pose"].ravel(), o["velocity"]] for _, o in sorted(info["objects"].items())]
    )


def snaps(d, idx, o, raw, i):
    d.mkdir(exist_ok=True, parents=True)
    a = {**o["rgb"], **{"raw_" + k: v for k, v in raw.items()}}
    for k in o["rgb"]:
        a["pose_" + k] = i["cameras"][k]["T"]
    np.savez(
        d / f"{idx:02d}.npz",
        **a,
        q=o["q"],
        pre=o["pre"],
        time_s=o["time_s"],
        frame_id=o["frame_id"],
        objects=state(i),
    )


def equal(t, b):
    v = np.abs(np.asarray(t) - np.asarray(b))
    return dict(
        pose_max=float(v[..., :16].max()),
        velocity_max=float(v[..., 16:].max()),
        position_max_mm=float(1000 * np.linalg.norm(v[..., 3:12:4], axis=-1).max()),
    )


def validate(d, mode, qual):
    actual = np.load(d / "trajectory.npy")
    if mode == "off":
        ref = np.asarray([actual[0]] * 3 + [actual[3]] * 3)
    else:
        ref = np.load(d.parent / "off/trajectory.npy")
    err = equal(actual, ref)
    assert err["pose_max"] < EPS_POS and err["velocity_max"] < EPS_VEL, (d, err)
    return err


def run(engine, mode, force=False, rate=240, folder=None):
    dest = Path(folder) if folder is not None else (BENCH if rate == 240 else RESULT / f"bench-{rate}")
    d = dest / engine / mode
    if not force and (d / "metrics.json").exists():
        print("exists", d)
        return
    d.mkdir(exist_ok=True, parents=True)
    if mode != "off" and not (d.parent / "off/metrics.json").exists():
        run(engine, "off", rate=rate, folder=folder)
    initial, actions = target()
    cfg = Config(engine=engine, quality=mode, seed=1209, led=True, chess=True, physics_hz=rate)
    substeps = cfg.physics_hz // cfg.hz
    report = dict(
        cfg=asdict(cfg),
        holdout="003656",
        rest=4,
        warmup=4,
        steps=N,
        repeats=RUNS,
        init=mem(),
        limits=[EPS_POS, EPS_VEL],
    )
    report["thread_limits"] = {
        key: os.environ.get("SORBONNE_KIT_" + key + "_THREADS") for key in ("PHYSICS", "RENDER")
    }
    t0 = now()
    with Env(cfg) as e:
        report["env_s"] = (now() - t0) / 1e9
        t0 = now()
        first, info = e.reset(options=initial)
        report["first_reset_s"] = (now() - t0) / 1e9
        print(
            engine,
            mode,
            "start",
            round(report["env_s"], 3),
            round(report["first_reset_s"], 3),
            len(info["objects"]),
        )
        report["names"] = sorted(info["objects"])
        # A first dynamic USD write can trigger deferred compiler work even
        # after a static warmup. Record it explicitly, then start each trial fresh.
        cold = now()
        first_move = e.step(actions[0])
        report["first_motion_ms"] = (now() - cold) / 1.0e6
        report["first_motion_parts_s"] = first_move[-1]["timings_s"]
        del first_move
        poses = []
        trials = []
        rows = []
        memory = []
        resets = []
        for moving in (False, True):
            kind = "motion" if moving else "static"
            cmds = actions if moving else [None] * N
            for j in range(RUNS):
                t0 = now()
                o, i = e.reset(options=initial)
                resets.append((now() - t0) / 1e6)
                for _ in range(report["warmup"]):
                    o, _, _, _, i = e.step(None)
                assert i["tick"] == substeps * report["warmup"] and i["contacts"]
                keep = j == RUNS - 1 and mode != "off" and mode not in CUDA_MODES
                if keep:
                    snaps(d / kind, 0, o, e.render(raw=True), i)
                data = []
                capture = []
                starts = now()
                for cmd in cmds:
                    t = now()
                    output = e.step(cmd)
                    elapsed = now() - t
                    data.append((elapsed, output))
                    if keep:
                        capture.append(e.render(raw=True))
                duration = (now() - starts) / 1e6
                sumsteps = sum(x for x, _ in data) / 1e6
                trials.append(
                    dict(
                        kind=kind,
                        iteration=j,
                        loop_ms=duration,
                        steps_ms=sumsteps,
                        hz=15000.0 / duration,
                    )
                )
                print(
                    engine,
                    mode,
                    kind,
                    j,
                    round(duration, 3),
                    "ms",
                    round(15000.0 / duration, 2),
                    "Hz",
                    flush=True,
                )
                traj = []
                for l, (ticks, (obs, r, term, limit, info)) in enumerate(data):
                    fid = report["warmup"] + l + 1
                    assert (
                        obs["tick"] == substeps * fid
                        and obs["time_s"] == fid / 15
                        and obs["frame_id"] == fid
                    )
                    assert not term and not limit and r == 0 and info["contacts"]
                    assert np.array_equal(obs["q"], (cmds[l] or initial)["q"])
                    assert len(obs["rgb"]) == (0 if mode == "off" else 4)
                    assert info.get("physics_events", obs["tick"]) == obs["tick"]
                    for k, image in obs["rgb"].items():
                        st = obs["frames"][k]
                        assert st == {a: obs[a] for a in ("time_s", "tick", "frame_id")}
                        assert (
                            image.dtype == np.uint8
                            and image.shape == (*RIG[k]["size"][::-1], 3)
                            and not image.flags.writeable
                        )
                    timings = {
                        key: 1000 * info["timings_s"].get(key, 0.0)
                        for key in ("physics", "update", "render", "read", "acquire", "rgb")
                    }
                    full = ticks / 1e6
                    ready = timings["acquire"] + timings["rgb"]
                    timings.update(
                        transport=timings["acquire"]
                        - sum(timings[a] for a in ("update", "render", "read")),
                        ready=ready,
                        full=full,
                        other=full - ready - timings["physics"],
                    )
                    rows.append(
                        dict(
                            kind=kind,
                            iteration=j,
                            local=l + 1,
                            tick=obs["tick"],
                            time_s=obs["time_s"],
                            **timings,
                            contacts=len(info["contacts"]),
                            drift_ns=1e9 * (info["solver_time"] - obs["time_s"]),
                            callback_drift_ns=1e9
                            * (info.get("callback_time", obs["time_s"]) - obs["time_s"]),
                        )
                    )
                    traj.append(state(info))
                    if keep and (moving or not l):
                        snaps(d / kind, l + 1, obs, capture[l], info)
                poses.append(np.array(traj))
                del data, capture, output, obs
                gc.collect()
                memory.append(mem())
                write(d / "progress.json", plain(dict(engine=engine, mode=mode, trials=trials)))
            if mode in CUDA_MODES:
                # The raw GPU readback is a separate diagnostic request. Retain
                # a matched 4th replay with these pinholes, outside the three
                # measured RGB-only loops. Compare its entire state path.
                o, i = e.reset(options=initial)
                for _ in range(report["warmup"]):
                    o, _, _, _, i = e.step()
                snaps(d / kind, 0, o, e.render(raw=True), i)
                stamps = []
                diagnostic = []
                t0 = now()
                for cmd in cmds:
                    output = e.step(cmd)
                    t1 = now()
                    pinholes = e.render(raw=True)
                    stamps.append((now() - t1) * 1.0e-6)
                    diagnostic.append((output, pinholes))
                elapsed = (now() - t0) * 1.0e-6
                err = equal([state(data[0][-1]) for data in diagnostic], poses[-1])
                assert err["pose_max"] < EPS_POS and err["velocity_max"] < EPS_VEL
                report.setdefault("diagnostics", {})[kind] = dict(
                    steps=N, with_pinholes_ms=elapsed, readback_ms=dist(stamps), match=err
                )
                for j, ((o, *_, i), pinholes) in enumerate(diagnostic):
                    if moving or j == 0:
                        snaps(d / kind, j + 1, o, pinholes, i)
                del diagnostic
        np.save(d / "trajectory.npy", np.array(poses))
        report["match"] = validate(d, mode, cfg)
        report["memory"] = memory
        report["trial"] = trials
        report["reset_ms"] = dist(resets)
        with (d / "times.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        report["statistics"] = {}
        for kind in ["static", "motion"]:
            g = [v for v in rows if v["kind"] == kind]
            stat = {
                a: dist([r[a] for r in g])
                for a in (
                    "physics",
                    "update",
                    "render",
                    "read",
                    "acquire",
                    "transport",
                    "rgb",
                    "ready",
                    "other",
                    "full",
                    "contacts",
                    "drift_ns",
                    "callback_drift_ns",
                )
            }
            stat["loop"] = dist([x["loop_ms"] for x in trials if x["kind"] == kind])
            stat["step_pass"] = sum(r["full"] <= 1000 / 15 for r in g)
            stat["ready_pass"] = sum(r["ready"] <= 1000 / 15 for r in g)
            stat["n"] = len(g)
            report["statistics"][kind] = stat
        before = e.time
        info = e.diagnostics()
        e.configure_render("off")
        assert e.time == before and not e.render()
        o, r, term, limit, i = e.step()
        assert o["tick"] == info["tick"] + substeps and not o["rgb"] and i["contacts"]
        report["disabled"] = mem()
        t0 = now()
    report["close_s"] = (now() - t0) / 1e9
    gc.collect()
    report["done"] = mem()
    assert not report["done"]["children"]
    report["time"] = time.strftime("%FT%T%z")
    print("ok", engine, mode, report["match"], report["done"])
    write(d / "metrics.json", plain(report))


if __name__ == "__main__":
    rate = int(sys.argv[sys.argv.index("--rate") + 1]) if "--rate" in sys.argv else 240
    run(sys.argv[1], sys.argv[2], "--force" in sys.argv, rate)
