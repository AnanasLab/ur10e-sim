"""Produce a small, timestamped contact sheet and MP4 directly from benchmark RGB."""

from tools.score import *
from PIL import Image, ImageDraw, ImageFont
import functools, subprocess

LABEL = {
    "shoulder_down": "Плечо",
    "wrist": "Запястье",
    "left": "Левая камера",
    "right": "Правая камера",
}
D = RESULT / "report" / "preview"
ORDER = ["wrist", "shoulder_down", "right", "left"]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans"


@functools.lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(FONT + ("-Bold" if bold else "") + ".ttf", size)


def run(early=False):
    variants = [
        ("real", None, "Запись", "00:36:56"),
        ("mujoco", "mj", "MuJoCo", "штатный"),
        ("mujoco", "fast", "Fast", "MuJoCo  /  GL"),
        ("mujoco", "studio", "Studio", "MuJoCo  /  GL"),
        ("isaac", "rtx-speed", "RTX Speed", "Isaac  /  5:3"),
        ("isaac", "rtx-sync", "RTX Sync", "Isaac  /  5:5")
        if early
        else ("isaac", "cycles", "Cycles", "Isaac  /  28 spp"),
    ]
    speed = {}
    for e, m, _, _ in variants[1:]:
        data = read(BENCH / e / m / "metrics.json")["statistics"]["motion"]
        speed[m] = data["full"]["p50"]
    D.mkdir(parents=True, exist_ok=True)
    tag = "live" if early else "motion"
    dest = D / (tag + ".mp4")
    still_dir = D if early else D / "cycles"
    still_dir.mkdir(parents=True, exist_ok=True)
    w, g = 488, 15
    W, H = w * 3 + 4 * g, 928
    W += W % 2
    # Hold the last frame for a further 4 output ticks. No interpolated poses.
    frames = []
    for i in range(16):
        id = f"move-003656-{i:02d}"
        ref = public(CASES[id])
        d = {"real": {k: img(ref["folder"] / (k + ".png")) for k in ORDER}}
        for e, m, *_ in variants[1:]:
            with np.load(path(e, m, id)) as f:
                d[m] = {k: f[k] for k in ORDER}
        for m in d:
            for k, raw in d[m].items():
                shape = (w, 366 if k in ("left", "right") else 274)
                d[m][k] = Image.fromarray(raw).resize(shape, Image.Resampling.LANCZOS)
        frames.append(d)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-framerate",
        "15",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-threads",
        "3",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    ocean = "#0e1e27"
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for index, k in enumerate(ORDER):
            for i, rec in enumerate(frames):
                a = Image.new("RGB", (W, H), ocean)
                pen = ImageDraw.Draw(a)

                def label(x, y, t, z=20, color="#EEF4F4", bold=False, right=False):
                    pen.text((x, y), t, font=font(z, bold), fill=color, anchor="ra" if right else "la")

                def fmt(ms):
                    return (f"{ms:.1f}" if ms < 1000 else f"{ms / 1000:.2f}").replace(".", ",") + (
                        " мс" if ms < 1000 else " с"
                    )

                label(g, 13, "SORBONNE", 21, "#92E7D1", True)
                label(185, 9, LABEL[k], 26, "#FFFDF3", True)
                label(W // 2, 13, "LED включены   /   003656   /   RGB", 20, "#A9C0CA")
                label(W - g, 12, f"t  =  {i / 15:.2f} с".replace(".", ","), 22, "#FDD698", True, True)
                pen.line((g, 54, W - g, 54), fill="#345561", width=3)
                pen.line((g, 54, g + int((W - 2 * g) * i / 15), 54), fill="#83E3C9", width=3)
                h = rec["real"][k].height
                for j, (e, m, title, subtitle) in enumerate(variants):
                    x = g + (j % 3) * (w + g)
                    y = 60 + (j // 3) * 413
                    tile = rec[m or "real"][k]
                    y += (366 - h) // 2
                    label(x, y + 5, title, 21, "#FDD698" if j == 0 else "#FFFFFF", True)
                    label(
                        x + w,
                        y + 8,
                        subtitle + ("   ·   " + fmt(speed[m]) if m else "   ·   камера"),
                        17,
                        "#B3C5CE",
                        False,
                        True,
                    )
                    a.paste(tile, (x, y + 36))
                label(
                    g,
                    890,
                    "Время шага по медиане   ·   4 камеры   ·   физика 240 Гц   ·   RTX 5090",
                    18,
                    "#BCD0DB",
                )
                label(
                    W - g,
                    890,
                    ("Боковые камеры ≈ 4,8 Гц   ·   " if k in ("left", "right") else "")
                    + "Замедлено в 4 раза",
                    18,
                    "#92E7D1",
                    False,
                    True,
                )
                if i == 9:
                    still = a.copy()
                    pen = ImageDraw.Draw(still)
                    pen.rectangle((0, 882, W, H), fill=ocean)
                    label(
                        g,
                        890,
                        "Время шага по медиане   ·   4 камеры   ·   физика 240 Гц   ·   RTX 5090",
                        18,
                        "#BCD0DB",
                    )
                    label(W - g, 890, "Отложенная серия   ·   9-й шаг", 18, "#92E7D1", False, True)
                    still.save(still_dir / (k + ".jpg"), quality=92, optimize=True)
                pipe.stdin.write(a.tobytes() * (4 if i < 15 else 8))
            print(k, flush=True)
    assert pipe.returncode == 0
    write(
        D / (tag + ".json"),
        dict(
            shots=ORDER,
            variants=variants,
            step_median_ms=speed,
            source="003656",
            frames=[dict(index=i, at=i / 15, copies=4 if i < 15 else 8) for i in range(16)],
        ),
    )
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    run("--quick" in sys.argv)
