"""Candidate comparison with physically shared Lights OFF/ON on the unmodified residual."""

from tools.cycles_search import *


def finalists():
    f = read(F / "cycles-b/selection.json")["params"]
    q = dict(
        reference(),
        blenderLED=f["blenderLED"],
        blenderEmission=f["blenderEmission"],
        ledPoints=f["ledPoints"],
        ledWidth=f["ledWidth"],
    )
    yield "ref", q
    yield "screen", f
    for i, arr in enumerate(qmc.Halton(17, seed=994).random(44)):
        x = arr.tolist()
        p = deepcopy(q)
        p.update(
            blenderExposure=-1.24 + 0.99 * x[0],
            blenderWorld=0.075 + 0.18 * x[1],
            spec=0.29 + 0.18 * x[2],
            rough=0.24 + 0.093 * x[3],
            coat=0.075 + 0.18 * x[4],
            coatRoughness=0.19 + 0.12 * x[5],
        )
        p.update(
            trans=0.87 + 0.093 * x[6],
            guard_trans=0.685 + 0.225 * x[7],
            wall_trans=0.875 + 0.097 * x[8],
            short_rough=0.34 + 0.17 * x[9],
            frost=0.364 + 0.231 * x[10],
        )
        L = p["lights"]
        L[0][0] += (x[11] - 0.5) * 0.165
        L[0][1] += (x[12] - 0.5) * 0.155
        L[0][5] *= 0.80 + 0.57 * x[13]
        L[1][5] *= 0.7 + 0.73 * x[14]
        L[4] = (
            [-0.21 + 0.22 * x[15], 0.67 + 0.55 * x[16], 2.18, 0.525, 0.145, 5.9] if i % 4 != 3 else L[4]
        )
        yield f"c{i:02d}", p


def main():
    dst = F / "cycles-c"
    dst.mkdir(exist_ok=True)
    c = Config(quality="cycles-preview", chess=True, cameras=C)
    d = Cycles(c, c.quality, False)
    links = last(fk(Q0, 0))
    cams = cameras(links)
    specs = objects(c, {})

    def test(name, p, led=False, quick=True):
        if (dst / name / "data.json").is_file():
            return read(dst / name / "data.json")
        p = dict(p, scale=60 if quick else 100, samples=6 if quick else 24)
        return trial(d, p, led, name, dst, links, cams, specs)

    try:
        d.reset(specs)
        pool = [test(tag, p) for tag, p in finalists()]
        leaders = sorted(pool, key=lambda r: r["score"])[:5]
        for r in pool[:2]:
            if r not in leaders:
                leaders.append(r)
        fine = [test("fine-" + r["tag"], r["params"], False, False) for r in leaders]
        chosen = sorted(fine, key=lambda r: r["score"])[0]
        on = [test(tag, q, True) for tag, q in led_candidates(chosen["params"])]
        finalists2 = sorted(on, key=lambda r: r["score"])[:5]
        final = [test("fine-" + r["tag"], r["params"], True, False) for r in finalists2]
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
                ranking={r["tag"]: r["score"] for r in [*pool, *fine, *on, *final]},
            ),
        )
        for k in C:
            tiles = [
                real(k),
                img(dst / "fine-ref" / (k + ".png")),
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
    main()
