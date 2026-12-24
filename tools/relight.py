"""Choose radiance gain and wall overlap on calibration frames."""

from tools.mj_materials import *
from tools.capture_room import load_mesh
import sorbonne.native as native

HOME = DEST / "relight-inward"


def run():
    HOME.mkdir(exist_ok=True, parents=True)
    tag = "relief-3-loose"
    loader = native.room_meshes
    base = read(DEST / "mj" / "selected.json")["selected"]["p"]
    profile = parameters()["roomProfile"]
    evaluations = []
    for mode in ("prior", "relief", "unlit", "t045", "t082", "t140", "t205"):

        def gen():
            for r in loader() if mode == "prior" else load_mesh(tag):
                yield r

        native.room_meshes = gen
        room = dict(
            profile,
            trim=float(mode[1:]) * 0.001 if mode.startswith("t") else 0.0,
            unlit=mode not in ("prior", "relief"),
        )

        def builder(cfg, spec):
            return make(cfg, spec, params_mj=dict(parameters(), **base, roomProfile=room))

        try:
            runs = [Pass(s, builder) for s in (False, True)]

            def measure(n, p, save=False):
                a, b = [
                    r.score(p, HOME / mode / ("on" if r.led else "off") if save else None) for r in runs
                ]
                mu = merge(a["avg"], b["avg"])
                val = mu["room"] + 0.93 * mu["noise"] + 0.045 * mu["walls"]
                info = dict(mode=mode, trial=n, p=p, avg=mu, value=val, led=b, off=a)
                return info

            scores = [measure(-1, dict(base, roomProfile=room))]
            if mode != "prior":
                for i, x in enumerate(qmc.Halton(6, seed=738).random(31)):
                    hue = np.array([0.88 + 0.12 * x[0], 0.93 + 0.069 * x[1], 1.0])
                    clr = hue * (0.42 + 0.58 * x[2])
                    det = mat(clr, 1.0, 0.0, 0.01, 0.92 * x[3])
                    pp = dict(
                        room,
                        emission=0.17 + 0.23 * x[4],
                        channels=[profile["channels"][0], 0.76 + 0.74 * x[5], profile["channels"][2]],
                    )
                    scores.append(measure(i, dict(base, roomProfile=pp, detail=det)))
            scores.sort(key=lambda t: t["value"])
            z = scores[0]
            print(
                mode,
                z["trial"],
                np.round([z["value"], z["avg"]["room"], z["avg"]["noise"], z["avg"]["walls"]], 2),
                flush=True,
            )
            measure(z["trial"], z["p"], True)
            evaluations += scores
            write(HOME / "trials.json", plain(evaluations))
        finally:
            native.room_meshes = loader
            for r in runs:
                r.close()
    evaluations.sort(key=lambda t: t["value"])
    write(HOME / "selected.json", plain(dict(selected=evaluations[0], tag=tag)))
    for k in ("left", "right", "shoulder_down"):
        a = ["prior", "relief", "unlit", "t045", "t082", "t140", "t205"]
        photos = [real(k, ON)] + [img(HOME / n / "on" / (k + ".png")) for n in a]
        if k == "shoulder_down":
            photos = [p[:334, 220:1370] for p in photos]
        else:
            photos = [p[:260] for p in photos]
        montage(
            photos, ["photo"] + a, HOME / (k + ".jpg"), 2, 170 if k == "shoulder_down" else 217, 534
        )


if __name__ == "__main__":
    run()
