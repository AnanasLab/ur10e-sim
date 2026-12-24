"""Independent summary of the checks relevant to the user. Reads only test products."""

from sorbonne.paths import *
from sorbonne.model import *
from sorbonne.cycles import plain
from pathlib import Path
import math, csv, sys

OUT = RESULT / "report"
ENGINES = ["mujoco", "isaac"]


def tab(f, arr):
    if not arr:
        return
    keys = list(dict.fromkeys(k for row in arr for k in row if not isinstance(row[k], (list, dict))))
    with (OUT / f).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in arr:
            writer.writerow({k: round(v, 8) if type(v) is float else v for k, v in row.items()})


def test_hz():
    rows = []
    grid = []
    for e in ENGINES:
        folder = RESULT / "bench-960" / e
        for f in sorted(folder.glob("*/metrics.json")):
            d = read(f)
            mode = f.parent.name
            assert d["cfg"]["physics_hz"] == 960 and d["cfg"]["hz"] == 15
            assert d["match"]["pose_max"] < 2e-6 and d["match"]["velocity_max"] < 2e-5
            for key, stats in d["statistics"].items():
                groups = [v["loop_ms"] for v in d["trial"] if v["kind"] == key]
                assert len(groups) == 3 and stats["n"] == 45
                t = dict(
                    engine=e,
                    mode=mode,
                    kind=key,
                    hz=960,
                    substeps=64,
                    n=stats["n"],
                    steps_ok=stats["step_pass"],
                    groups_ok=int(np.sum(np.array(groups) <= 1000)),
                    loop_p50_ms=stats["loop"]["p50"],
                    peak_at_first_motion_ms=d["first_motion_ms"],
                )
                t.update({"trial_%d_ms" % (j + 1): v for j, v in enumerate(groups)})
                t.update(
                    {
                        k + "_" + p + "_ms": stats[k][p]
                        for k in ("full", "ready", "physics", "acquire", "rgb")
                        for p in ("p50", "p95")
                    }
                )
                rows.append(t)
        for hz in [240, 960]:
            a = read(RESULT / "penetration" / ("release-" + str(hz)) / (e + ".json"))
            assert len(a["motion"]) == 1512 and len(a["static"]) == 840
            for r in (0.003, 0.008, 0.013):
                for v in (0.1, 0.38, 0.69, 1.0, 1.5, 2.1):
                    s = [
                        q
                        for q in a["motion"]
                        if abs(q["r_mm"] - 1000 * r) < 0.0001 and abs(q["speed"] - v) < 1e-6
                    ]
                    assert len(s) == 84
                    row = dict(
                        engine=e,
                        hz=hz,
                        r_mm=r * 1000,
                        speed_m_s=v,
                        n=len(s),
                        contact=sum(v["first"] is not None for v in s),
                        inward=sum(v["positive_normal"] for v in s),
                        escaped=sum(v["final_mm"] < -6.5 for v in s),
                        crossed_inner=sum(v["min_gap_mm"] < -v["r_mm"] for v in s),
                        past_outer_final=sum(
                            (
                                v["final_mm"]
                                + 2 * v["r_mm"]
                                + (11.5 if v["part"].startswith("Clear") else 7)
                            )
                            < -0.01
                            for v in s
                        ),
                        min_gap_mm=min(v["min_gap_mm"] for v in s),
                        min_final_mm=min(v["final_mm"] for v in s),
                    )
                    grid.append(row)
                    if hz == 960:
                        assert not row["escaped"]
    tab("high-rate.csv", rows)
    tab("wall-impact.csv", grid)
    return dict(high_rate=rows, impacts=grid)


def verify_physics():
    out = {}
    for e in ENGINES:
        a = read(RESULT / f"physics-{e}.json")
        b = read(RESULT / f"contract-{e}.json")
        z = read(RESULT / f"probes-{e}.json")
        c = read(RESULT / "dial" / (e + ".json"))
        occ = read(RESULT / f"occupied-{e}.json")
        assert (
            len(z) == 38 and len(c) == 138 and all(i["correct"] for i in c) and all(i["ok"] for i in z)
        )
        assert a["steps"] == 9000 and a["ticks"] == 144960 and a["worker_gone"] and a["recreate"]
        assert (
            occ["solid"]["success"] == occ["solid"]["n"] == 386 and occ["solid"]["success_names"] == 79
        )
        assert all(t["correct"] == t["outside_deadband"] for t in occ["pads"]["summary"].values())
        out[e] = dict(
            timing={k: v for k, v in a.items() if k != "fall"},
            contract=b,
            geometry_n=len(z),
            dial_n=len(c),
            dial_max_mm=max(abs(v["delta_mm"] or 0.0) for v in c),
            witnesses=occ["solid"]["success"],
            parts=occ["solid"]["success_names"],
            pad_checks=occ["pads"]["summary"],
        )
    out["fall"] = read(RESULT / "pair.json")
    out["inertia"] = read(RESULT / "inertia-pair.json")
    out["touch"] = {k: x for k, x in read(RESULT / "touch.json").items() if k not in ("rows", "gap")}
    out["dimensions"] = [
        {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
        for r in read(RESULT / "zone/profiles.json")
    ]
    dif = read(RESULT / "contact-held.json")
    out["held_grid"] = {
        name: dict(n=len(dif[name]), mean_rmse=float(np.mean([v["rmse"] for v in dif[name]])))
        for name in ("production", "physx", "default")
    }
    return out


def lasting():
    timing = []
    energy = []
    base = RESULT / "endurance"
    paths = sorted(base.glob("*/*/metrics.json")) + sorted(
        (RESULT / "speed/sustained").glob("*/*/*/metrics.json")
    )
    for f in paths:
        tag = "standard" if base in f.parents else f.parents[2].name
        o = read(f)
        s = o["samples"]
        e = f.parent.parent.name
        m = f.parent.name
        assert o["steps"] == 9000 and o["run_s"] == 600 and not o["after"]["children"]
        z = np.load(f.parent / "trace.npz")
        timings = z["full"]
        intervals = timings.reshape(-1, 15).sum(1)
        assert (
            len(timings) == 9000
            and sum(timings <= 1000 / 15) == o["pass_count"]
            and sum(intervals <= 1000) == o["loops_pass"]
        )
        threads = o.get("thread_limits", {})
        r = dict(
            variant=tag,
            thread_limit_physics=threads.get("PHYSICS") or "16",
            thread_limit_render=threads.get("RENDER") or "16",
            engine=e,
            mode=m,
            run_s=o["run_s"],
            steps=o["steps"],
            warm=o["warm"],
            wall_s=o["wall_s"],
            mean_hz=9000 / o["wall_s"],
            steps_ok=o["pass_count"],
            groups_ok=o["loops_pass"],
            phase_error_ms=max(abs(v["solver_delta_ms"]) for v in s),
            callback_delta_ms=s[-1].get("callback_delta_ms"),
            max_shift_mm=o["max_delta_mm"],
            restore_s=o["restore_seconds"],
            **o["restore"],
            min_motion=o["min_motion"],
            rss_after=o["after"]["rss_mib"],
        )
        for key in ("full", "ready", "physics"):
            for q in ("p50", "p95", "max"):
                r[key + "_" + q + "_ms"] = o[key + "_ms"][q]
        for tag, key in [("rss", "rss_mib"), ("gpu", "gpu_used_mib")]:
            v = [y[key] for y in s]
            r.update(
                {
                    tag + "_first_mib": v[0],
                    tag + "_last_mib": v[-1],
                    tag + "_min_mib": min(v),
                    tag + "_peak_mib": max(v),
                }
            )
        if "groups_ms" in z:
            assert len(z["groups_ms"]) == 600 and sum(z["groups_ms"] <= 1000) == o["measured_in_time"]
            r.update(
                wall_groups_ok=o["measured_in_time"],
                wall_max_group_ms=max(z["groups_ms"]),
                close_graphics_s=o["disable_after_s"],
                read_s=o["read_without_disable_s"],
            )
            ref = np.load(base / e / m / "trace.npz")
            assert ref["xyz"].shape == z["xyz"].shape
            r["max_difference_default_mm"] = 1000 * np.max(
                np.linalg.norm(z["xyz"] - ref["xyz"], axis=-1)
            )
        timing.append(r)
        for line in s:
            energy.append(dict(variant=tag, engine=e, mode=m, **line))
    tab("endurance.csv", timing)
    tab("memory.csv", energy)
    return timing


def scheduling():
    base = RESULT / "speed"
    rows = []
    for f in sorted((base / "kit-threads").glob("physics-*.json")):
        d = read(f)
        lim = d["limit"] or 16
        assert max(d["difference"].values()) < 1.0e-8
        for name in ("moving", "held"):
            z = d["samples"][name]
            rows.append(
                dict(
                    mode="off",
                    trial=f.stem,
                    physics=lim,
                    render="",
                    kind=name,
                    steps=330 if name == "moving" else 60,
                    p50_ms=z["p50"],
                    p95_ms=z["p95"],
                    max_ms=z["max"],
                    **d["difference"],
                )
            )
    for f in sorted((base / "jitter").glob("pool-*/summary.json")):
        _, a, b, c = f.parent.name.split("-")
        d = read(f)
        assert d["count"] == 330 and d["total"] == 22
        rows.append(
            dict(
                mode="rtx-speed",
                trial=c,
                physics=int(a),
                render=int(b),
                kind="moving",
                steps=d["count"],
                p50_ms=d["p"][0],
                p95_ms=d["p"][1],
                p99_ms=d["p"][2],
                max_ms=d["p"][3],
                steps_ok=d["within"],
                groups_ok=d["loops"],
                groups=d["total"],
            )
        )
    if rows:
        tab("threads.csv", rows)
    return rows


def device_results():
    rows = []
    base = RESULT / "devices"
    probe = {}
    for f in sorted([*base.glob("*/off/metrics.json"), *base.glob("*/rtx-now/results.json")]):
        a = read(f)
        key = f.parent.parent.name
        for kind, b in a.get("results", a.get("statistics", {})).items():
            whole = b["step" if "step" in b else "full"]
            s = dict(
                label=key,
                kind=kind,
                physics="gpu" if key.startswith("gpu") or key == "freshgpu" else "cpu",
                endpoint=a.get("endpoint", "off"),
                n=b["n"],
                ok=b.get("success", b.get("step_pass")),
                step_p50_ms=whole["p50"],
                step_p95_ms=whole["p95"],
                median_15_ms=b["loop"]["p50"],
            )
            for n in ("ready", "rgb", "render", "read", "physics"):
                for stat in ("p50", "p95"):
                    s[n + "_" + stat + "_ms"] = b[n][stat]
            rows.append(s)
        if a.get("checks"):
            ds = [rec for group in a["checks"] for rec in group["data"].values()]
            probe[key] = dict(
                n=len(ds),
                peak=max(v["max"] for v in ds),
                mean_abs_max=max(v["mean"] for v in ds),
                differing=sum(v["count"] for v in ds),
                values=sum(math.prod(v["shape_out"]) for v in ds),
            )
    x = base / "freshcpu" / "off" / "trajectory.npy"
    y = base / "freshgpu" / "off" / "trajectory.npy"
    if x.exists() and y.exists():
        a, b = np.load(x), np.load(y)
        delta = np.linalg.norm(a[..., 3:12:4] - b[..., 3:12:4], axis=-1) * 1000
        probe["solvers"] = dict(
            max_mm=delta.max(),
            count=delta.size,
            repeat_max=max(
                float(np.abs(v[i] - v[j]).max())
                for v in [a, b]
                for i, j in [(0, 1), (0, 2), (3, 4), (3, 5)]
            ),
        )
    tab("devices.csv", rows)
    return dict(conditions=rows, deltas=probe)


def folded():
    d = RESULT / "folded"
    p = read(d / "metric.json")
    by = read(d / "displacement.json")["intervals"]
    records = []
    for k, item in p["scores"].items():
        a = item["test"]
        assert a["n"] == 123
        r = a["image_px"]
        u = a["board_mm"]
        w = u["width_mae"]
        q = dict(
            mode=k,
            n=a["n"],
            center_mae_px=r["center_error"]["mean"],
            center_p95_px=r["center_error"]["p95"],
            center_mae_mm=u["center_error"]["mean"],
            width_x_mae_mm=w[0],
            width_y_mae_mm=w[1],
            real_width_x_mm=u["width_real"][0],
            real_width_y_mm=u["width_real"][1],
            sim_width_x_mm=u["width_sim"][0],
            sim_width_y_mm=u["width_sim"][1],
            peak_mae=a["peak"]["mae"],
            board_mae=a["mae"],
            profile_mae=a["profile_mae"],
        )
        for sec, g in by.items():
            t = g["modes"][k]["total"]
            q[f"displacement_{sec}s_mae_mm"] = t["err_mm"]["mean"]
            q[f"displacement_{sec}s_wins"] = t["better_than_fixed"]
        records.append(q)
    tab("highlight.csv", records)
    return records


def run(strict):
    OUT.mkdir(exist_ok=True, parents=True)
    data = dict(
        physics=verify_physics(),
        rates=test_hz(),
        endurance=lasting(),
        threads=scheduling(),
        devices=device_results(),
        highlight=folded(),
    )
    if strict:
        assert len(data["endurance"]) == 4 and len(data["devices"]["conditions"]) == 12
        assert len(data["rates"]["high_rate"]) == 22
        assert len(data["highlight"]) == 21 and len({r["mode"] for r in data["highlight"]}) == 21
        assert len(data["threads"]) == 22 and any(r["variant"] == "kit8" for r in data["endurance"])
    write(OUT / "verification.json", plain(data))
    print(
        "timing rows",
        len(data["rates"]["high_rate"]),
        "long",
        len(data["endurance"]),
        "cpu/gpu",
        len(data["devices"]["conditions"]),
    )


if __name__ == "__main__":
    run("--strict" in sys.argv)
