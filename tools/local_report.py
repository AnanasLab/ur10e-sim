"""Compact standalone comparison. Originals and all numerically scored RGBs live on the server."""

from tools.score import *
from PIL import Image
from io import BytesIO
import base64

OUT = RESULT / "report"
GALLERY = ROOT / "viewer/public/im"
SHOT = "move-003656-09"
MENU = [
    ("mujoco", "mj"),
    ("mujoco", "fast"),
    ("mujoco", "studio"),
    ("isaac", "rtx-speed"),
    ("isaac", "rtx-still"),
    ("isaac", "cycles"),
]


def data_uri(frame, maxdim=840, quality=89):
    photo = Image.fromarray(frame) if isinstance(frame, np.ndarray) else Image.open(frame)
    photo.thumbnail((maxdim, int(0.675 * maxdim)), Image.Resampling.LANCZOS)
    f = BytesIO()
    photo.convert("RGB").save(f, format="WEBP", method=5, quality=quality)
    return "data:image/webp;base64," + base64.b64encode(f.getvalue()).decode("ascii")


def compact(x):
    if isinstance(x, list):
        return [compact(a) for a in x]
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    if type(x) == float:
        return round(x, 6) if np.isfinite(x) else None
    return x


def collect(strict=True):
    bench = read(OUT / "comparison.json")
    summary = read(OUT / "verification.json")
    if strict:
        assert len(bench["speed"]) == 76 and not bench["missing"]
        assert (
            len(summary["endurance"]) == 4
            and len(summary["highlight"]) == 21
            and len(summary["devices"]["conditions"]) == 12
        )
    images = {}
    reference = public(CASES[SHOT])
    for k in C:
        images["real-" + k] = data_uri(reference["folder"] / (k + ".png"), 1000, 92)
    menu = []
    for e, m in MENU:
        if not path(e, m, SHOT).exists() or not stats_file(e, m, SHOT).exists():
            if strict:
                raise RuntimeError("Missing motion frame for " + m)
            continue
        data = sample(e, m, SHOT)
        est = read(stats_file(e, m, SHOT))["cameras"]
        for k in C:
            images[m + "-" + k] = data_uri(data[k])
            images[m + "-raw-" + k] = data_uri(data["raw_" + k])
        menu.append(
            dict(
                engine=e,
                mode=m,
                per={
                    k: {p: metrics.get(p) for p in ("raw_mae", "mae", "ssim", "fg_mae", "piece_edge")}
                    for k, metrics in est.items()
                },
            )
        )
    for e in ENGINES:
        for i in ("empty", "drop"):
            for k in ("wrist", "right"):
                images[e + "-" + i + "-" + k] = data_uri(RESULT / "exports" / e / i / (k + ".png"), 620)
    keys = "engine mode renderer kind step_median_ms step_p95_ms cpu_rgb_median_ms median_15_ms groups_under_1s steps_under_66ms sets_per_s physics_p50_ms mae ssim fg_mae piece_edge cell_de76 shadow_mae held-on_mae shift-off_mae speedup_over_cycles delta_mae_vs_cycles".split()
    speed = [{k: l.get(k) for k in keys} for l in bench["speed"]]
    H = summary["highlight"]
    with (RESULT / "folded/highlight.csv").open() as f:
        t = [r for r in csv.DictReader(f) if r["held"] == "True"]
    assert len(t) == 123
    trail = {
        m: [[round(float(q[f"{m}_{axis}_mm"]), 2) for axis in ("x", "y", "wx", "wy")] for q in t]
        for m in ["real"] + [s["mode"] for s in H]
    }
    gallery_keys = ("real", "mj", "studio", "rtx-speed", "rtx", "cycles")
    for m in gallery_keys:
        for i in (123, 182, 239):
            images[m + "-fold-" + str(i)] = data_uri(
                GALLERY / f"fold-{i:03d}" / (m + "_shoulder_down.webp"), 392, 85
            )
    scores = {i["engine"] + "-" + i["mode"]: i for i in bench["timing"] if i["kind"] == "motion"}
    menu = [
        dict(i, time=scores[i["engine"] + "-" + i["mode"]]["step_p95_ms"])
        for i in menu
        if i["engine"] + "-" + i["mode"] in scores
    ]
    assert menu
    return compact(
        dict(
            menu=menu,
            images=images,
            rows=speed,
            endurance=summary["endurance"],
            gpu=summary["devices"]["conditions"],
            between=bench["between"],
            highlight=H,
            trail=trail,
            time=[round(float(r["t"]), 2) for r in t],
            shots=read(RESULT / "motion/003656/sequence.json")["rows"][9]["shots"],
        )
    )


def main():
    data = collect("--draft" not in sys.argv)
    template = (ROOT / "viewer/offline.html").read_text()
    assert template.count("/*REPORT*/") == 1
    dest = OUT / "Sorbonne.html"
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    dest.write_text(template.replace("/*REPORT*/", text))
    print(dest, dest.stat().st_size, len(data["images"]), "images")


if __name__ == "__main__":
    main()
