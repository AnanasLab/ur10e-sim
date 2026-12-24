"""Select shared material on OFF images, cross-check both light modes, fit strip power on ON only."""

from tools.cycles_fit import *
from pathlib import Path
import math

dst = F / "cycles-b"
dst.mkdir(exist_ok=True)


def variants():
    p = reference()
    p.update(ledPoints=light()["ledPoints"], blenderExposure=-1.0, blenderWorld=0.14)
    v = small(light(), True)
    yield "ref", p
    yield "fit", v
    for i, arr in enumerate(qmc.Halton(18, seed=42147).random(78)):
        r = arr.tolist()
        q = deepcopy(p)
        w = r[0]
        L = np.array(p["lights"]) * (1 - w) + np.array(v["lights"]) * w
        L[:4, -1] *= np.array(
            [0.56 + 1.25 * r[1], 0.58 + 1.58 * r[2], 0.54 + 1.12 * r[3], 0.54 + 1.32 * r[4]]
        )
        L[0, 0] += (r[5] - 0.5) * 0.11
        L[0, 1] += (r[6] - 0.5) * 0.16
        L[4] = np.array(v["lights"][4] if r[7] > 0.42 else p["lights"][4])
        q.update(
            lights=L.tolist(),
            blenderExposure=-1.52 + 1.43 * r[8],
            blenderWorld=0.045 + 0.38 * r[9],
            rough=0.227 + 0.125 * r[10],
            spec=0.25 + 0.42 * r[11],
            coat=0.017 + 0.31 * r[12],
            coatRoughness=0.19 + 0.13 * r[13],
            trans=0.80 + 0.17 * r[14],
            wall_trans=0.77 + 0.215 * r[15],
            guard_trans=0.59 + 0.29 * r[16],
            frost=0.31 + 0.4 * r[17],
        )
        yield "trial%02d" % i, q


def led_candidates(p):
    for i, (power, e, size) in enumerate(
        itertools.product([0.18, 0.85, 2.0, 4.0, 8.0, 12.0], [0.18, 1.0, 3.0, 7.0], [0.012, 0.017])
    ):
        yield "strip%02d" % i, dict(p, blenderLED=power, blenderEmission=e, ledWidth=size)


def run():
    c = Config(quality="cycles-preview", chess=True, cameras=C)
    d = Cycles(c, c.quality, False)
    links = last(fk(Q0, 0))
    cams = cameras(links)
    specs = objects(c, {})

    def test(name, p, led=False, quick=True):
        if (dst / name / "data.json").is_file():
            return read(dst / name / "data.json")
        p = dict(p, scale=50 if quick else 100, samples=4 if quick else 14)
        return trial(d, p, led, name, dst, links, cams, specs)

    try:
        d.reset(specs)
        base = test("blend", reference(), quick=False)
        d.call("surround", [(v["path"], v["tex"], v["data"].tobytes()) for v in room_meshes()])
        quick = [test(tag, p) for tag, p in variants()]
        rank = sorted(quick, key=lambda r: r["score"])
        leaders = rank[:5] + [r for r in rank if r["tag"] in ("ref", "fit") and r not in rank[:5]]
        fine = [test("fine-" + r["tag"], r["params"], False, False) for r in leaders]
        chosen = sorted(fine, key=lambda r: r["score"])[0]
        on = [test(tag, q, True) for tag, q in led_candidates(chosen["params"])]
        finalists = sorted(on, key=lambda r: r["score"])[:5]
        final = [test("fine-" + r["tag"], r["params"], True, False) for r in finalists]
        chosen2 = sorted(final, key=lambda r: r["score"])[0]
        p = deepcopy(chosen2["params"])
        p.pop("samples")
        p.pop("scale")
        write(
            dst / "selection.json",
            dict(
                off=chosen,
                on=chosen2,
                params=p,
                ranking={r["tag"]: r["score"] for r in [*rank, *fine, *on, *final]},
            ),
        )
        for k in C:
            tags = [base, chosen, chosen2]
            tiles = [
                real(k),
                img(dst / base["tag"] / (k + ".png")),
                img(dst / chosen["tag"] / (k + ".png")),
                real(k, ON),
                img(dst / chosen2["tag"] / (k + ".png")),
                img(dst / chosen2["tag"] / (k + "-raw.png")),
            ]
            montage(
                tiles,
                ["Four", "base", chosen["tag"], "lit", chosen2["tag"], "raw"],
                dst / (k + ".jpg"),
                3,
                240 if k in C[:2] else 320,
                426,
            )
        print(chosen["tag"], chosen2["tag"], chosen["score"], chosen2["score"])
    finally:
        d.close()


if __name__ == "__main__":
    run()
