"""Scene and camera replacement at unchanged time, including non-chess props in a chess world."""

import hashlib
from tests.contract import near, raises
from tests.benchmark import *
from tools.plate import put


def difference(x, y):
    return float(np.mean(np.abs(x.astype("f") - y)))


def objects_mixed():
    red = block(
        "red", pose=table_pose(0.39, -0.08, 0.14), size=[0.08, 0.06, 0.09], color=[1.0, 0.012, 0.02]
    )
    ball = sphere(
        "blue", radius=0.033, xyz=at_table(0.37, 0.105, 0.15), color=[0.04, 0.07, 0.95], fixed=True
    )
    knight = dict(
        name="extra", kind="piece", symbol="N", pose=table_pose(-0.39, 0.06, 0.02), mass=0.013
    )
    return [red, ball, knight]


def run(engine, mode):
    d = RESULT / "compose" / engine / mode
    d.mkdir(exist_ok=True, parents=True)
    cfg = Config(engine=engine, robot=False, cameras=("wrist",), quality=mode, seed=421)
    data = {"engine": engine, "quality": mode}
    with Env(cfg) as e:
        o, i = e.reset()
        assert "q" not in o and not i["objects"] and set(o["rgb"]) == {"wrist"}
        blank = o["rgb"]["wrist"]
        put(d / "blank.png", blank)
        mixed = objects_mixed()
        o, i = e.reset(options={"objects": mixed})
        assert set(i["objects"]) == {"blue", "red", "extra"} and i["tick"] == 0
        start = o["rgb"]["wrist"]
        put(d / "objects.png", start)
        assert e.observe()[0]["rgb"]["wrist"] is start and e.render("wrist")["wrist"] is start
        raises(lambda: e.configure_render(cameras=("bogus",)))
        raises(lambda: e.render("right"))
        assert e.render("wrist")["wrist"] is start
        data["mixed_diff"] = difference(start, blank)
        assert data["mixed_diff"] > 0.21, data
        o, r, done, limit, i = e.step()
        assert i["tick"] == 16 and i["objects"]["red"]["pose"][2, 3] < mixed[0]["pose"][2, 3] - 0.018
        fixed = state(i)
        snapshot = e.state()
        e.configure_render(cameras=("right", "wrist"), led=True)
        a, b = e.observe()
        assert e.cfg.led and a["tick"] == 16 and set(a["frames"]) == {"right", "wrist"} and b["led"]
        near(fixed, state(b))
        assert e.time == 1 / 15
        led = a["rgb"]["wrist"]
        put(d / "light.png", led)
        put(d / "right.png", a["rgb"]["right"])
        data["led_diff"] = difference(led, o["rgb"]["wrist"])
        assert data["led_diff"] > 0.4, data
        e.configure_render(quality="off", cameras=())
        assert not e.render() and not e.observe()[0]["frames"]
        for _ in range(8):
            e.step()
        a, i = e.restore(snapshot)
        assert i["tick"] == 16 and not a["rgb"]
        near(fixed, state(i))
        e.configure_render("fast", False, "left")
        assert set(e.render()) == {"left"} and set(e.diagnostics()["cameras"]) == {"left"}
        assert e.time == 1 / 15
        q = e.observe()[1]
        q["objects"]["red"]["pose"][:] = 0
        near(fixed, state(e.diagnostics()))
        e.close()
    with Env(
        Config(engine=engine, robot=True, chess=True, cameras=("shoulder_down",), quality=mode)
    ) as e:
        layout = read(ART / "replay.json")["initial"]
        layout["pieces"] = {
            k: x for k, x in layout["pieces"].items() if k in ("a1", "h8", "d1", "g6", "c2")
        }
        layout["objects"] = objects_mixed()
        o, i = e.reset(options=layout)
        assert len(i["objects"]) == 5 + len(layout["pieces"])
        put(d / "combined.png", o["rgb"]["shoulder_down"])
        o, r, term, limit, i = e.step()
        assert i["tick"] == 16 and i["contacts"] and not term
        data["combined_bodies"] = sorted(i["objects"])
    gc.collect()
    data["after"] = mem()
    assert not data["after"]["children"]
    write(d / "verified.json", plain(data))
    print("verified", data, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
