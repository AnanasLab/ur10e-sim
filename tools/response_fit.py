"""Reference camera response fit from 2 known groups. Keep raw and observed images."""

from sorbonne import *
from tools.grade import *
from tools.coatings import panel_score
from tools.scenarios import case
import time, sys


def fit(mode, dest, save=False, engine="mujoco"):
    for led in (False, True):
        suffix = "on" if led else "off"
        d = dest / (mode + "-" + suffix)
        with Env(Config(chess=True, quality=mode, engine=engine, led=led)) as e:
            o, i = e.reset(options=case("002259" if led else "000622")["placement"])
            if mode.startswith("rtx"):
                o, _, _, _, i = e.step()
            raws = e.render(raw=True)
            out = {}
            scores = {}
            for k, raw in raws.items():
                b, lut, stats = grade(k, raw, led)
                put(d / (k + ".png"), b)
                put(d / (k + "-raw.png"), raw)
                out[k] = lut.tolist()
                a = real(k, ON if led else OFF)
                stats.update(
                    on_full=mae(a, b), before=mae(a, lens(raw, k)), panels=panel_score(b, a, k)
                )
                scores[k] = stats
            write(d / "profile.json", out)
            write(d / "score.json", scores)
            print(
                mode,
                suffix,
                "obj/panel/full/before",
                [
                    [
                        round(s[j] if j != "panels" else s["panels"][j], 2)
                        for j in ("obj", "panels", "on_full", "before")
                    ]
                    for s in scores.values()
                ],
                "timing",
                round(sum(i["timings_s"][j] for j in ("acquire", "rgb")) * 1e3, 2),
            )
            if save:
                (ART / "response").mkdir(exist_ok=True)
                write(ART / "response" / (mode + "-" + suffix + ".json"), out)


def preview(dest, modes, label=""):
    for k in C:
        tiles = []
        labels = []
        for led in (False, True):
            suffix = "on" if led else "off"
            tiles.append(real(k, ON if led else OFF))
            labels.append("reference " + suffix)
            for mode in modes:
                tiles.append(img(dest / (mode + "-" + suffix) / (k + ".png")))
                labels.append(mode)
        montage(
            tiles, labels, dest / (label + k + ".jpg"), len(modes) + 1, 236 if k in C[:2] else 315, 420
        )


if __name__ == "__main__":
    args = sys.argv[1:]
    save = "--save" in args
    if save:
        args.remove("--save")
    dest = F / args.pop(0)
    for m in args:
        fit(m, dest, save)
    for j in range(0, len(args), 3):
        preview(dest, args[j : j + 3], "" if j == 0 else f"{j // 3 + 1}-")
