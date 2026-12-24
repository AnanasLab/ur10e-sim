from sorbonne import *
from sorbonne.model import *
import sys, time, cv2 as cv, hashlib


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    assert cv.imwrite(str(p), x[:, :, ::-1])


def run(engine, quality, led=False):
    d = RESULT / "preview" / f"{engine}-{quality}-{int(led)}"
    cfg = Config(engine=engine, quality=quality, led=led, chess=True)
    with Env(cfg) as e:
        o, i = e.reset()
        obs = []
        for j in range(7):
            if j:
                x = time.perf_counter()
                o, _, _, _, i = e.step(dict(q=Q0 + [0.085 if j in (2, 3, 4) else 0, 0, 0, 0, 0, 0]))
                print(
                    "step",
                    j,
                    round(1000 * (time.perf_counter() - x), 2),
                    "ms",
                    i["timings_s"],
                    "contacts",
                    len(i["contacts"]),
                )
            raw = e.render(raw=True)
            for k, img in o["rgb"].items():
                if j in (0, 1, 2, 3, 4, 5):
                    save(d / f"{k}-{j}.png", img)
                if j == 0:
                    save(d / f"{k}-raw.png", raw[k])
            obs.append(o["rgb"])
        print(
            "differences",
            {
                k: [
                    round(float(np.mean(cv.absdiff(obs[i][k], obs[j][k]))), 3)
                    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (1, 4), (4, 5), (5, 6), (1, 6)]
                ]
                for k in CAMERAS
            },
        )
        assert len(i["contacts"]) > 0


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
