"""Audit matched benchmark sequences and combine timing, physics, registration and RGB metrics."""

from tools.score import *
from tests.benchmark import equal, dist, EPS_POS, EPS_VEL

OUT = RESULT / "report"
LABELS = [
    "mae",
    "ssim",
    "raw_mae",
    "lens_mae",
    "fg_mae",
    "fg_edge",
    "chess_mae",
    "stand_mae",
    "arm_mae",
    "piece_mae",
    "piece_edge",
    "board_mae",
    "cell_de76",
    "cf_de76",
    "shadow_mae",
    "rim_error",
    "real_y",
    "render_y",
    "real_sd",
    "render_sd",
    "real_clip",
    "render_clip",
    "contrast_real",
    "contrast_render",
    "auc_real",
    "auc_render",
    "base_mae",
    "wall_mae",
    "clear_mae",
    "led_mae",
    "glare_area",
    "glare_pred",
    "glare_delta_px",
    "bg_mae",
]


def family(e, m):
    if m == "off":
        return "off"
    if m in NATIVE_MODES:
        return "native MuJoCo"
    if m in RAY_MODES:
        return "native Isaac RTX" if e == "isaac" else "external Isaac RTX"
    if m in CYCLES_MODES:
        return "external Cycles"
    return "external OpenGL"


def score_bench(e, m, kind, force):
    d = BENCH / e / m / kind
    static = kind == "static"
    save = QUAL / "bench" / e / m / (kind + ".json")
    if not force and save.exists() and save.stat().st_mtime > (d / "01.npz").stat().st_mtime:
        return read(save)
    save.parent.mkdir(exist_ok=True, parents=True)
    records = []
    for j in range(1, 2 if static else 16):
        id = "move-003656-%02d" % (0 if static else j)
        q = public(CASES[id])
        if static:
            with np.load(d / "01.npz") as r:
                obs = {}
                for k in C:
                    assert r[k].dtype == np.uint8 and r[k].shape == tuple(RIG[k]["size"][::-1]) + (3,)
                    assert np.max(abs(r["pose_" + k] - q["cams"][k])) < 2e-6
                    a = img(q["folder"] / (k + ".png"))
                    obs[k] = photometry(k, q, a, r[k], r["raw_" + k])
        else:
            obs = read(stats_file(e, m, id))["cameras"]
        for k, r in obs.items():
            row = dict(engine=e, mode=m, kind=kind, camera=k, reference=id, local_frame=j)
            for x in LABELS:
                row[x] = r.get(x)
            records.append(row)
    write(save, records)
    return records


def test_alignment(e, m):
    data = read(RESULT / "sensors" / e / m / "check.json")
    assert not data["after"]["children"]
    if m == "off":
        return dict()
    assert data.get("usable") and all(q["ok"] for q in data["jump"].values()) and data["grip"]["ok"]
    p = data["ball_score"]
    return dict(
        ab_camera=max(max(r["ratio_A"], r["ratio_B"]) for r in data["jump"].values()),
        ab_pre=max(data["grip"]["ratio_A"], data["grip"]["ratio_B"]),
        ball_visible=sum(r["n"] for r in p.values()),
        ball_transitions=sum(r["changed"] for r in p.values()),
        ball_mae_px={k: r["aligned_px"] for k, r in p.items()},
        ball_prev_px={k: r["lagged_px"] for k, r in p.items()},
    )


def build(strict=False, force=False):
    OUT.mkdir(exist_ok=True)
    timing = []
    quality = []
    bundle = []
    sensor = []
    missing = []
    cross = []
    required = [(e, "off") for e in ENGINES] + list(modes())
    for e, m in required:
        d = BENCH / e / m
        if not (d / "metrics.json").exists():
            missing.append([e, m, "benchmark"])
            continue
        r = read(d / "metrics.json")
        assert r["names"] == read(BENCH / e / "off/metrics.json")["names"]
        assert (
            r["cfg"]["cameras"] == list(C)
            and r["cfg"]["led"]
            and r["cfg"]["physics_hz"] == 240
            and r["cfg"]["hz"] == 15
        )
        actual = np.load(d / "trajectory.npy")
        assert actual.shape == (6, 15, 34, 22) and np.isfinite(actual).all()
        delta = equal(actual, np.load(d.parent / "off/trajectory.npy"))
        assert delta["pose_max"] < EPS_POS and delta["velocity_max"] < EPS_VEL
        assert not r["done"]["children"]
        if (RESULT / "sensors" / e / m / "check.json").exists():
            checks = test_alignment(e, m)
            sensor.append(dict(engine=e, mode=m, **checks))
        else:
            missing.append([e, m, "sensors"])
            checks = {}
        if (PAIRS / e / m / "verified.json").exists():
            pairs = read(PAIRS / e / m / "verified.json")
            assert len(pairs) == 12
            for key, ref in pairs.items():
                assert ref["episode_time"] == 1 / 15 and ref["led"] == CASES[key][-1]
                err = equal(
                    np.load(PAIRS / e / m / key / "state.npy"),
                    np.load(PAIRS / e / "off" / key / "state.npy"),
                )
                assert err["pose_max"] < EPS_POS and err["velocity_max"] < EPS_VEL
        else:
            missing.append([e, m, "pairs"])
        for kind, b in r["statistics"].items():
            seq = [a["loop_ms"] for a in r["trial"] if a["kind"] == kind]
            assert len(seq) == 3 and b["n"] == 45
            line = dict(
                engine=e,
                mode=m,
                renderer=family(e, m),
                kind=kind,
                repeats=3,
                count=b["n"],
                cpu_rgb_median_ms=b["ready"]["p50"],
                cpu_rgb_p95_ms=b["ready"]["p95"],
                step_median_ms=b["full"]["p50"],
                step_p95_ms=b["full"]["p95"],
                step_max_ms=b["full"]["max"],
                sets_per_s=15000 / b["loop"]["p50"],
                median_15_ms=b["loop"]["p50"],
                groups_under_1s=sum(v <= 1000 for v in seq),
                steps_under_66ms=b["step_pass"],
                rgb_under_66ms=b["ready_pass"],
                **{"trial_" + str(i + 1) + "_ms": v for i, v in enumerate(seq)},
                peak_rss_mib=max(v["rss_mib"] for v in r["memory"]),
                peak_gpu_board_mib=max(v["gpu_used_mib"] for v in r["memory"]),
                close_s=r["close_s"],
                start_s=r["env_s"] + r["first_reset_s"],
                reset_median_ms=r["reset_ms"]["p50"],
                abs_solver_drift_ns=max(abs(b["drift_ns"][v]) for v in ["min", "max"]),
                abs_callback_drift_ns=max(abs(b["callback_drift_ns"][v]) for v in ["min", "max"])
                if e == "isaac"
                else None,
                **delta,
            )
            for v in ("physics", "update", "render", "read", "transport", "acquire", "rgb", "other"):
                for stat in ["p50", "p95"]:
                    line[v + "_" + stat + "_ms"] = b[v][stat]
            timing.append(line)
            if m == "off":
                continue
            if not stats_file(e, m, "move-003656-15").exists():
                missing.append([e, m, "score"])
                continue
            rows = score_bench(e, m, kind, force)
            quality.extend(rows)
            qs = render_mean([{k: r.get(k) for k in LABELS} for r in rows])
            qs["camera_images"] = qs.pop("n")
            summary = {**line, **qs}
            for series in [
                "held-on",
                "shift-off",
                "clutter-off",
                "extra-on",
                "fit-on",
                "fit-off",
                *("motion-" + g for g in MORE),
            ]:
                src = [stats_file(e, m, i) for i in CASES if domain(i) == series]
                if not all(f.exists() for f in src):
                    missing.append([e, m, series])
                    continue
                avg = render_mean(
                    [{k: s.get(k) for k in LABELS} for f in src for s in read(f)["cameras"].values()]
                )
                for j in [
                    "fg_mae",
                    "cell_de76",
                    "mae",
                    "ssim",
                    "fg_edge",
                    "shadow_mae",
                    "piece_edge",
                    "auc_render",
                    "rim_error",
                ]:
                    summary[series + "_" + j] = avg.get(j)
            bundle.append(summary)
        print(
            e,
            m,
            "pass",
            r["statistics"]["motion"]["step_pass"],
            "max Δ",
            delta["position_max_mm"],
            flush=True,
        )
    idx = {(s["engine"], s["mode"], s["kind"]): s for s in bundle}
    for r in bundle:
        for ref in ("rtx-still", "cycles", "sh3"):
            base = idx.get((r["engine"], ref, r["kind"]))
            if not base:
                continue
            r["speedup_over_" + ref] = base["median_15_ms"] / r["median_15_ms"]
            for key in (
                "mae",
                "ssim",
                "fg_mae",
                "board_mae",
                "cell_de76",
                "piece_edge",
                "shadow_mae",
                "rim_error",
            ):
                if r.get(key) != None and base.get(key) != None:
                    r["delta_" + key + "_vs_" + ref] = r[key] - base[key]
    if all((BENCH / e / "off" / "trajectory.npy").exists() for e in ENGINES):
        a, b = [np.load(BENCH / e / "off" / "trajectory.npy") for e in ENGINES]
        for tag, S in [("static", slice(3)), ("motion", slice(3, None))]:
            x, y = a[S], b[S]
            p = 1e3 * np.linalg.norm(x[..., 3:12:4] - y[..., 3:12:4], axis=-1)
            rot = lambda z: z[..., :16].reshape(*z.shape[:-1], 4, 4)[..., :3, :3]
            diff = rot(x) @ rot(y).swapaxes(-1, -2)
            angle = np.rad2deg(
                np.arccos(np.clip(0.5 * (np.trace(diff, axis1=-2, axis2=-1) - 1), -1, 1))
            )
            cross.append(
                dict(
                    kind=tag,
                    n=p.size,
                    max_p_mm=float(p.max()),
                    median_p_mm=float(np.median(p)),
                    max_R_deg=float(angle.max()),
                    max_linear_m_s=float(np.linalg.norm(x[..., 16:19] - y[..., 16:19], axis=-1).max()),
                    max_angular_rad_s=float(np.linalg.norm(x[..., 19:] - y[..., 19:], axis=-1).max()),
                )
            )
    tabfile(OUT / "speed-quality.csv", bundle)
    tabfile(OUT / "latency.csv", timing)
    tabfile(OUT / "matched-rgb.csv", quality)
    write(
        OUT / "comparison.json",
        plain(dict(timing=timing, speed=bundle, sensors=sensor, between=cross, missing=missing)),
    )
    print(
        "timing",
        len(timing),
        "RGB",
        len(quality),
        "rows",
        len(bundle),
        "missing",
        len(missing),
        missing[:4],
        "between",
        cross,
    )
    if strict:
        assert (
            not missing
            and len(timing) == 2 * len(required)
            and len(quality) == 64 * (len(required) - 2)
        )
        assert len(list(csv.DictReader(open(QUAL / "per-frame.csv")))) == 4 * (
            len(CASES) * (len(required) - 2) + len(ORIG)
        )
        assert len(list(csv.DictReader(open(QUAL / "cross.csv")))) == 4 * len(CASES) * len(MODES)


if __name__ == "__main__":
    build("--strict" in sys.argv, "--force" in sys.argv)
