"""Frosted acrylic diffuse visibility from the independent geometry of the supports."""

from tools.shield_fields import *
from tools import rtx_panels as driver

D = DEST / "aperture2"
driver.HOME = D


def trial():
    p = light()
    out = [("control", dict(p, shield={}))]
    for j, x in enumerate((0.0, 0.26, 0.55, 0.72, 0.92)):
        for q in (1.0, 1.35):
            tag = f"s{j}-{int(q * 100)}"
            settings = build(1.0, x, 0.12, q, tag)
            out.append((tag, dict(p, shield=settings)))
    for i, w in enumerate((1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0)):
        out.append((f"led{i}", dict(p, shield=dict(out[5][1]["shield"], radiance=[w, w]))))
    return out


def run():
    recipes = trial()
    b = driver.trial(True, recipes, "degree", 10, True, 10, 5)
    print(
        "degree",
        [(name, round(s["avg"]["walls"], 2), round(s["avg"]["render"], 2)) for name, s in b.items()],
    )
    compare(D / "degree", []) if False else None
    for k in C:
        tiles = [window(real(k, ON), k)]
        labels = ["photo"]
        for name in ["control", "s2-100", "s3-135", "s4-100", "led2", "led4", "led5", "led6", "led7"]:
            a = img(D / "degree" / name / "on" / (k + ".png"))
            tiles.append(window(a, k))
            labels.append(name)
        m, w, h = {
            "wrist": (5, 135, 421),
            "shoulder_down": (1, 905, 145),
            "right": (2, 450, 169),
            "left": (2, 450, 169),
        }[k]
        montage(tiles, labels, D / (k + ".jpg"), m, h, w)


if __name__ == "__main__":
    run()
