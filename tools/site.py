"""Build the private viewer's compact index and per-frame metric files."""

from tools.webassets import *
from collections import Counter
import json
from itertools import chain

MODENAMES = {
    "sh3": "GL · SH3",
    "studio": "GL · Studio",
    "soft": "GL · Soft",
    "room": "GL · Room",
    "fast": "GL · Fast",
    "draft": "GL · Draft",
    "mj": "MuJoCo · штатный",
    "mj-low": "MuJoCo · ½",
    "rtx": "RTX · полный",
    "rtx-still": "RTX · 8 проходов",
    "rtx-room": "RTX · малый фон",
    "rtx-cuda": "RTX · CUDA, 10 отскоков",
    "rtx-sync": "RTX · CUDA, 5 отскоков",
    "rtx-speed": "RTX · CUDA, 5 общих / 3 зеркальных",
    "rtx-low": "RTX · ½",
    "rtx-live": "RTX · ½, синхр.",
    "rtx-now": "RTX · 1×, синхр.",
    "rtx-single": "RTX · 1 проход",
    "cycles": "Cycles · 28 spp",
    "cycles-preview": "Cycles · 6 spp",
}
TITLES = {
    "003656": "00:36:56 · старт",
    "003656b": "00:36:56 · e4",
    "001548": "00:15:48 · старт",
    "001548b": "00:15:48 · Nf3",
    "000622": "00:06:22 · Four",
    "002259": "00:22:59 · старт",
    "212636": "21:26:36 · сдвиг доски",
    "221651": "22:16:51 · сдвиг доски",
    "004215": "00:42:15 · старт",
    "004215b": "00:42:15 · после хода",
    "191536": "19:15:36 · фотографии",
    "234932": "23:49:32 · лишние предметы",
}
NAMES = {
    "empty": "Пустой стенд",
    "stand": "С роботом",
    "drop": "Два предмета",
    "chess": "Шахматы",
    "chess_led": "Шахматы и LED",
}
REDUCED = "mae ssim real_y render_y real_sd render_sd real_clip render_clip fg_mae fg_edge bg_mae chess_mae stand_mae board_mae board_edge piece_mae piece_edge clock_mae base_mae wall_mae clear_mae arm_mae pad_mae raw_mae lens_mae raw_y raw_std raw_clip raw_edge contrast_real contrast_render auc_real auc_render figures cell_de76 cf_de76 shadow_mae drop_real drop_render rim_real rim_sim rim_error led_mae glare_delta_px glare_area glare_pred".split()


def compact(x):
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [compact(v) for v in x]
    if isinstance(x, float):
        return round(x, 5) if np.isfinite(x) else None
    return x


def output(name, data):
    f = PUB / name
    f.parent.mkdir(exist_ok=True, parents=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(compact(data), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    )
    tmp.replace(f)


def speed():
    out = {}
    for e, m in modes():
        f = BENCH / e / m / "metrics.json"
        if not f.exists():
            continue
        row = read(f)
        out[e + "-" + m] = {
            kind: {
                **{
                    k: [r[k]["p50"], r[k]["p95"]]
                    for k in (
                        "full",
                        "ready",
                        "physics",
                        "acquire",
                        "update",
                        "render",
                        "read",
                        "transport",
                        "rgb",
                        "loop",
                    )
                },
                "pass": r["step_pass"],
                "n": r["n"],
            }
            for kind, r in row["statistics"].items()
        }
    q = read(QUAL / "summary.json")
    for r in q:
        key = r["engine"] + "-" + r["mode"]
        if key in out:
            out[key][r["series"] + "-score"] = {
                k: r.get(k)
                for k in ("fg_mae", "mae", "ssim", "cell_de76", "piece_edge", "shadow_mae", "n")
            }
    return out


def present(id, slug, cams, raw=False, tiny=False):
    return all(done(stem(id, slug, k), 0, raw, tiny) for k in cams)


def usable(id):
    moving = seq(id) == "motion"
    if not present(id, "real", C, False, moving):
        return []
    stats = {}
    order = []
    for e, m in chain(modes(), (("control", m) for m in ORIG) if id == "000622" else []):
        slug = e + "-" + m
        f = stats_file(e, m, id)
        if not f.exists() or not present(id, slug, C, e != "control", moving):
            continue
        data = read(f)
        r = data["cameras"]
        stats[slug] = {k: {n: v[n] for n in REDUCED if v.get(n) is not None} for k, v in r.items()}
        for k, v in data.get("alternative", {}).items():
            stats[slug][k]["adjusted"] = {n: v[n] for n in REDUCED if v.get(n) is not None}
        if moving and (PHASE / "left-test.json").exists():
            assert all("adjusted" in stats[slug][k] for k in ("left", "right")), (
                "rebuild motion scores",
                slug,
                id,
            )
        order.append(slug)
    output("frames/" + id + ".json", stats)
    return ["real", *order]


def corners(shots):
    return {
        k: {n: r.get(n) for n in ("frame", "t", "error_ms", "count")}
        for k, r in shots.items()
        if k in C
    }


def folds():
    import tools.folded as f

    stats = read(FOLD / "metric.json")
    series = []
    for d in csv.DictReader(open(FOLD / "highlight.csv")):
        i = int(d["i"])
        id = "fold-%03d" % i
        series.append(
            dict(
                id=id,
                frame=int(d["frame"]),
                t=float(d["t"]),
                held=d["held"] == "True",
                q1=float(d["q1_deg"]),
                phase=d["phase"],
                cell=d["cell"],
                tag=float(d["tag_error"]),
                data={
                    slug: {
                        k: float(d[slug + "_" + k])
                        for k in (
                            "u_px",
                            "v_px",
                            "wu_px",
                            "wv_px",
                            "x_mm",
                            "y_mm",
                            "wx_mm",
                            "wy_mm",
                            "center_error_px",
                            "board_rgb_mae",
                        )
                        if d.get(slug + "_" + k)
                    }
                    for slug in ["real", "fixed", *stats["modes"]]
                },
            )
        )
    assert len(series) == 246 and sum(r["held"] for r in series) == 123
    order = [
        s
        for s in ("real", *stats["modes"])
        if all(present(d["id"], s, [f.K], s != "real", True) for d in series)
    ]
    output("frames/fold.json", series)
    return dict(
        id="fold",
        label="Пешка · 8×4",
        group="fold",
        series="fold",
        n=len(series),
        led=False,
        cameras=[f.K],
        choices=order,
    )


def site(strict=False):
    sets = []
    for clip in ["003656", *MORE]:
        move = read(RESULT / "motion" / clip / "sequence.json")
        origin = PHASE.parent / clip
        frames = []
        choices = None
        phases = {
            k: read(origin / (k + "-test.json"))
            for k in ("left", "right")
            if (origin / (k + "-test.json")).exists()
        }
        if strict:
            assert len(phases) == 2
        for v in move["rows"]:
            id = "move-" + clip + "-%02d" % v["i"]
            available = usable(id)
            choices = available if choices is None else [x for x in choices if x in available]
            shifted = {}
            for k, meta in phases.items():
                c = meta["comparison"][v["i"]]
                assert c["orig"]["frame"] == v["shots"][k]["frame"]
                if strict:
                    assert present(id, "shifted", [k], False, True)
                shifted[k] = dict(
                    **corners({k: c["alternative"]})[k],
                    lag=meta["lag_ms"],
                    before=c["orig_cost"],
                    after=c["alternative_cost"],
                )
            frames.append(
                dict(
                    id=id,
                    t=v["video_s"],
                    sim=v["sim_s"],
                    q=v["q"],
                    pre=v["pre"],
                    shots=corners(v["shots"]),
                    adjusted=shifted,
                )
            )
        clock = ":".join([clip[:2], clip[2:4], clip[4:]])
        powered = read(RESULT / "cases" / clip / "case.json")["led"]
        label = f"{clock} · {'LED вкл.' if powered else 'LED выкл.'}"
        sets.append(
            dict(
                id="move" if clip == "003656" else "move-" + clip,
                clip=clip,
                clock=clock,
                label=label,
                group="motion",
                series="motion",
                led=powered,
                cameras=C,
                choices=choices,
                frames=frames,
                n=len(frames),
            )
        )
    for id, title in TITLES.items():
        v = read(RESULT / "cases" / id / "case.json")
        p = v["placement"]
        choices = usable(id)
        if len(choices) <= 1 and not strict:
            continue
        sets.append(
            dict(
                id=id,
                label=title,
                group="static",
                series=domain(id),
                led=v["led"],
                cameras=C,
                choices=choices,
                n=1,
                frames=[
                    dict(
                        id=id,
                        shots=corners(v["shot"].get("shots", {})) if id != "000622" else {},
                        pre=p.get("pre", 0),
                        q=p.get("q", Q0.tolist()),
                    )
                ],
                assumed="assumed" in v["q_source"],
                angle=v["angle_deg"],
                offset=v["board_offset_mm"],
                source=v["video"],
            )
        )
    sets.append(folds())
    for name, title in NAMES.items():
        id = "native-" + name
        if not all(present(id, e, C) for e in ENGINES):
            continue
        sets.append(
            dict(
                id=id,
                label=title,
                group="native",
                series="native",
                led=name == "chess_led",
                cameras=C,
                choices=ENGINES,
                n=1,
                frames=[dict(id=id)],
            )
        )
    perf = speed()
    result = dict(
        title="Sorbonne",
        sets=sets,
        modes=MODENAMES,
        perf=perf,
        sizes={k: v["size"] for k, v in RIG.items() if k in C},
    )
    print(
        "sets",
        len(sets),
        "engines × modes",
        len(perf),
        "choices",
        [(v["id"], len(v["choices"])) for v in sets],
    )
    if strict:
        assert len(sets) == 19 + len(MORE) and len(perf) == len(list(modes()))
        for v in sets:
            expected = {"fold": len(read(FOLD / "metric.json")["modes"]) + 1, "native": 2}.get(
                v["group"], len(perf) + 1 + (len(ORIG) if v["id"] == "000622" else 0)
            )
            assert len(v["choices"]) == expected, (v["id"], v["choices"], expected)
    output("atlas.json", result)


if __name__ == "__main__":
    site("--strict" in sys.argv)
