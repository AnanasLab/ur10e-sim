"""Continuous 600 s with live camera motion, plus a replay from disk. No video buffering."""

from tests.benchmark import *


def series(engine, mode, seconds=600, experiment=None):
    assert seconds % 2 == 0 and seconds >= 2
    base = RESULT / "endurance"
    if experiment:
        if not experiment.replace("-", "").isalnum():
            raise ValueError("Expected an experiment name")
        base = RESULT / "speed" / "sustained" / experiment
    where = base / engine / mode
    where.mkdir(exist_ok=True, parents=True)
    opt, fw = target()
    reverse = fw[-2::-1] + [dict(q=opt["q"], pre=opt["pre"])]
    actions = fw + reverse
    assert len(actions) == 30
    c = Config(engine=engine, quality=mode, seed=1209, led=True, chess=True)
    first = mem()
    samples = []
    N = 15 * seconds
    full = np.empty(N)
    ready = np.empty(N)
    phys = np.empty(N)
    positions = np.empty((N + 1, 34, 3))
    parts = {
        name: np.zeros(N)
        for name in (
            "render",
            "read",
            "update",
            "transport",
            "rgb",
            "mailbox",
            "device_to_host",
            "annotator",
            "wall_elapsed",
        )
    }
    real_windows = []
    threads = {key: os.environ.get("SORBONNE_KIT_" + key + "_THREADS") for key in ("PHYSICS", "RENDER")}

    def measure(info, idx):
        positions[idx] = [v["pose"][:3, 3] for _, v in sorted(info["objects"].items())]

    with Env(c) as env:
        obs, info = env.reset(options=opt)
        for j in range(60):
            obs, _, _, _, info = env.step(actions[j % 30])
        measure(info, 0)

        def sample(i, info, episode=env):
            vals = mem()
            vals.update(
                simulated_s=i / 15,
                clock_s=info["time_s"],
                contacts=len(info["contacts"]),
                tick=info["tick"],
                solver_delta_ms=1000 * (info["solver_time"] - info["time_s"]),
                history_groups=len(episode.history),
            )
            if "callback_time" in info:
                vals["callback_delta_ms"] = 1000 * (info["callback_time"] - info["time_s"])
            if i:
                d = full[max(0, i - 450) : i]
                vals.update(p95_ms=np.percentile(d, 95), hz=1000 / np.mean(d))
            samples.append(plain(vals))
            write(where / "progress.json", samples)
            print(
                engine,
                mode,
                "time",
                i / 15,
                "s",
                round(vals["rss_mib"], 2),
                "MiB",
                "contacts",
                vals["contacts"],
                flush=True,
            )

        sample(0, info)
        h0 = now()
        prev = None
        has_motion = []
        for i in range(N):
            cmd = actions[i % 30]
            t = now()
            if i % 15 == 0:
                group_start = t
            obs, r, term, limit, info = env.step(cmd)
            stop = now()
            full[i] = (stop - t) * 1e-6
            if (i + 1) % 15 == 0:
                real_windows.append((stop - group_start) * 1.0e-6)
            for name, arr in parts.items():
                arr[i] = info["timings_s"].get(name, 0.0) * 1000
            parts["wall_elapsed"][i] = (stop - h0) * 1.0e-6
            ready[i] = (info["timings_s"]["acquire"] + info["timings_s"]["rgb"]) * 1000
            phys[i] = info["timings_s"]["physics"] * 1000
            fid = 61 + i
            assert obs["tick"] == 16 * fid and obs["time_s"] == fid / 15 and obs["frame_id"] == fid
            assert info.get("physics_events", obs["tick"]) == obs["tick"] and not (term or limit)
            assert len(obs["frames"]) == 4 and all(
                v["tick"] == fid * 16 for v in obs["frames"].values()
            )
            assert np.array_equal(obs["q"], cmd["q"]) and info["contacts"]
            for k, frame in obs["rgb"].items():
                assert frame.dtype == np.uint8 and frame.shape == tuple(RIG[k]["size"][::-1]) + (3,)
            if i % 15 == 14:
                v = obs["rgb"]["wrist"][::8, ::8].astype(float)
                if prev is not None:
                    has_motion.append(float(np.abs(v - prev).mean()))
                prev = v
            measure(info, i + 1)
            if (i + 1) % 450 == 0 or i + 1 == N:
                sample(i + 1, info)
        elapsed = (now() - h0) / 1e9
        assert min(has_motion) > 1 and np.isfinite(positions).all()
        before = state(info)
        snap = where / "final.episode"
        env.save(snap)
        saved_size = snap.stat().st_size
        t = now()
        env.configure_render("off")
        cleared = now()
        obs, info = env.restore(snap)
        replay_s = (now() - t) / 1e9
        a = equal(before, state(info))
        assert obs["frame_id"] == N + 60 and a["pose_max"] < EPS_POS and a["velocity_max"] < EPS_VEL
        print("restored", a, "seconds", round(replay_s, 2))
    del sample, env, obs, info
    gc.collect()
    last = mem()
    assert not last["children"]
    np.savez_compressed(
        where / "trace.npz",
        full=full,
        ready=ready,
        phys=phys,
        xyz=positions,
        groups_ms=np.asarray(real_windows),
        **parts,
    )
    data = dict(
        config=asdict(c),
        steps=N,
        warm=60,
        run_s=seconds,
        wall_s=elapsed,
        step_wall_s=full.sum() / 1000,
        thread_limits=threads,
        disable_after_s=(cleared - t) / 1e9,
        read_without_disable_s=replay_s - (cleared - t) / 1e9,
        measured_groups=dist(real_windows),
        measured_in_time=int((np.array(real_windows) <= 1000).sum()),
        pass_count=int((full <= 1000 / 15).sum()),
        loops_pass=int((full.reshape(-1, 15).sum(1) <= 1000).sum()),
        full_ms=dist(full),
        ready_ms=dist(ready),
        physics_ms=dist(phys),
        min_motion=min(has_motion),
        max_delta_mm=1000 * np.max(np.linalg.norm(positions - positions[0], axis=-1)),
        start=first,
        samples=samples,
        after=last,
        restore=a,
        restore_seconds=replay_s,
        bytes_on_disk=saved_size,
    )
    write(where / "metrics.json", plain(data))
    print(
        "done",
        engine,
        mode,
        seconds,
        "p95",
        data["full_ms"]["p95"],
        "pass",
        data["pass_count"],
        "delta mm",
        data["max_delta_mm"],
    )


if __name__ == "__main__":
    series(
        sys.argv[1],
        sys.argv[2],
        int(sys.argv[3]) if len(sys.argv) > 3 else 600,
        sys.argv[4] if len(sys.argv) > 4 else None,
    )
