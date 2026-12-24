"""Visibility check of native file loads, including accidental occlusion by camera housings."""

from tools.percept import *
import sys


def verify(engine, d=None, strict=True):
    d = d or RESULT / "exports" / engine
    refdir = F / "set7" / ("mj-off" if engine == "mujoco" else "rtx-now-off")
    rows = {}
    tiles = []
    titles = []
    ok = True
    for name in ["empty", "stand", "drop", "chess", "chess_led"]:
        rows[name] = {}
        data = read(d / name / "verified.json")
        assert len(data["images"]) == 4 and abs(data["time"] - 1) < 1.0e-5
        for k in C:
            a = img(d / name / (k + ".png"))
            assert a.shape == tuple(RIG[k]["size"][::-1]) + (3,)
            ref = img(refdir / (k + "-raw.png"))
            v = lens(a, k)
            target = lens(ref, k)
            m, labels = load("000622", k)
            use = (m >= 1) & (m <= 4)
            fld = (m == 5) | (m == 6)
            score = dict(
                fg_diff=mean(cv.mean(cv.absdiff(v, target), mask=np.uint8(m != 0))[:3]),
                chess_diff=mean(cv.mean(cv.absdiff(v, target), mask=np.uint8(use))[:3]),
                field_dark_fraction=mean(luma(v)[fld] < 18),
                chess_edge=boundary(edges(luma(target)), edges(luma(v)), use),
            )
            rows[name][k] = score
            if name in ("chess", "chess_led"):
                if not (
                    score["chess_edge"] > 0.62 and score["chess_diff"] < (18 if name == "chess" else 65)
                ):
                    ok = False
            if not (score["field_dark_fraction"] < 0.10):
                ok = False
            tiles.append(a)
            titles.append(name + " " + k)
        print(
            engine,
            name,
            "chess",
            [
                (
                    round(r["chess_diff"], 2),
                    round(r["chess_edge"], 3),
                    round(r["field_dark_fraction"], 3),
                )
                for r in rows[name].values()
            ],
        )
    montage(tiles, titles, d.parent / (engine + ".jpg"), 4, 170, 286)
    write(d / "visibility.json", dict(ok=ok, rows=rows))
    print("passed", ok)
    if strict:
        assert ok


if __name__ == "__main__":
    verify(sys.argv[1], strict="--report" not in sys.argv)
