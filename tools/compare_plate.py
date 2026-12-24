"""Small, explicitly calibration-only contact sheet from the actual optics run."""

from tools.plate import *
from PIL import Image, ImageDraw, ImageFont


def run():
    d = RESULT / "report"
    d.mkdir(parents=True, exist_ok=True)
    names = [
        ("real", "Камера"),
        ("mj", "MuJoCo"),
        ("rtx-speed", "RTX · 5 / 3"),
        ("studio", "Studio · GL"),
    ]
    for flag, ref in [("off", OFF), ("on", ON)]:
        w = 388
        m = 16
        gap = 5
        top = 96
        H = top + 291 + 218 + 218 + gap * 2 + m
        W = 2 * m + 4 * w + 3 * gap
        a = Image.new("RGB", (W, H), (15, 26, 32))
        draw = ImageDraw.Draw(a)

        def label(x, y, t, z=22, color="#F4F4ED", bold=False):
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf", z
            )
            draw.text((x, y), t, font=font, fill=color)

        label(m, 12, "Sorbonne   /   LED " + flag.upper(), 23, "#9DEACF", True)
        label(
            360,
            16,
            "Калибровка  ·  "
            + ("00:06:22" if flag == "off" else "00:22:59")
            + "  ·  справа, с плеча и с запястья   /   RGB после оптики",
            18,
            "#AFBDC0",
        )
        for col, (mode, title) in enumerate(names):
            x = m + col * (w + gap)
            label(x, 57, title, 21, "#F9DEA1" if col == 0 else "#EDF0ED", True)
            y = top
            for k in ("right", "shoulder_down", "wrist"):
                h = 291 if k == "right" else 218
                b = (
                    real(k, ref)
                    if mode == "real"
                    else img(F / "optics" / (mode + "-" + flag) / (k + ".png"))
                )
                a.paste(Image.fromarray(b).resize((w, h), Image.Resampling.LANCZOS), (x, y))
                y += h + gap
        a.save(d / ("acrylic-" + flag + ".jpg"), quality=92, optimize=True)


if __name__ == "__main__":
    run()
