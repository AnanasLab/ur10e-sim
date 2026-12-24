"""Static calibration and independent validation. All modes see the same measured inputs."""

from tests.benchmark import *
from tools.scenarios import case, ALL
from tools.plate import put

PAIRS = RESULT / "paired"


def runpairs(engine, mode, force=False):
    d = PAIRS / engine / mode
    cfg = Config(engine=engine, chess=True, quality=mode, seed=1209, led=False)
    score = {}
    if (d / "verified.json").exists() and not force:
        print("exists", d)
        return
    d.mkdir(exist_ok=True, parents=True)
    with Env(cfg) as e:
        for led in (False, True):
            rows = [(id, case(id)) for id in ALL if case(id)["led"] == led]
            for id, q in rows:
                dst = d / id
                if (dst / "state.json").exists() and not force:
                    score[id] = read(dst / "state.json")
                    continue
                if e.led != led:
                    e.configure_render(mode, led=led)
                start = now()
                o0, i0 = e.reset(options=q["placement"])
                o, _, _, _, i = e.step()
                assert i["contacts"] and o["tick"] == 16 and i["led"] == led
                elapsed = (now() - start) / 1e9
                raw = e.render(raw=True)
                assert len(raw) == (0 if mode == "off" else 4)
                for k, v in raw.items():
                    assert v.shape == o["rgb"][k].shape
                dst.mkdir(exist_ok=True, parents=True)
                if raw:
                    snaps(dst, 1, o, raw, i)
                pose = state(i)
                np.save(dst / "state.npy", pose)
                if mode != "off":
                    base = np.load(d.parent / "off" / id / "state.npy")
                    err = equal(pose, base)
                    assert err["pose_max"] < EPS_POS and err["velocity_max"] < EPS_VEL, (id, err)
                else:
                    err = None
                summary = dict(
                    mode=mode,
                    engine=engine,
                    led=led,
                    seed=cfg.seed,
                    elapsed=elapsed,
                    contacts=len(i["contacts"]),
                    check=err,
                    episode_time=o["time_s"],
                    count=len(pose),
                    names=sorted(i["objects"]),
                    difference=equal(pose, state(i0)),
                    change_0_1={
                        k: float(np.mean(np.abs(o0["rgb"][k].astype("f") - o["rgb"][k].astype("f"))))
                        for k in raw
                    },
                )
                score[id] = plain(summary)
                print(
                    engine,
                    mode,
                    id,
                    led,
                    "n",
                    len(pose),
                    "contacts",
                    len(i["contacts"]),
                    "dz",
                    round(summary["difference"]["position_max_mm"], 3),
                    "ms",
                    round(1000 * elapsed),
                    flush=True,
                )
                write(dst / "state.json", score[id])
    assert len(score) == len(ALL)
    for id, q in score.items():
        assert q["engine"] == engine and q["mode"] == mode and case(id)["led"] == q["led"]
        if mode != "off":
            assert (d / id / "01.npz").exists()
    write(d / "verified.json", score)


if __name__ == "__main__":
    runpairs(sys.argv[1], sys.argv[2], "--force" in sys.argv)
