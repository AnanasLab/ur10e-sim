"""Only the public API is used for simulation, state and observations."""

from sorbonne import *
from sorbonne.paths import RESULT, write
import numpy as np, sys, json, psutil, tempfile, hashlib
from pathlib import Path
from dataclasses import replace


def near(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=2.0e-6)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return
    raise AssertionError("Expected " + str(exc))


class BoxTime(Task):
    def reset(self, rng, opt):
        self.counter = 0
        self.events = [0]
        self.ties = rng
        opt.setdefault(
            "objects",
            [
                block("A", xyz=at_table(0.27, rng.uniform(-0.135, -0.11), 0.154)),
                sphere("B", xyz=at_table(-0.12, 0.071, 0.18), velocity=[0.035, 0, 0, 0.0, 0.0, 0.26]),
                block("stand", xyz=at_table(0.42, -0.19, 0.1), fixed=True),
            ],
        )
        return opt

    def transition(self, obs, info):
        self.counter += 1
        self.events.append(len(info["contacts"]))
        return (
            self.counter / 19.0,
            False,
            self.counter >= 19,
            dict(trial=self.counter, tie=float(self.ties.uniform()), contact=self.events[-1]),
        )


class PoseNumbers(Replay):
    """Test adapter maps an index to a known recorded pose."""

    def reset(self):
        self.seen = 0
        self.last = 0

    def decode(self, action, q, pre, offsets):
        if action is None:
            return q, pre, offsets
        self.seen += 1
        self.last = action
        return super().decode(
            {"q": Q0 + [0.022 * action, 0, 0, 0, 0, 0], "pre": min(220, action * 21)}, q, pre, offsets
        )


def vector(e):
    m = e.diagnostics()
    return np.concatenate(
        [
            *[np.r_[v["pose"].ravel(), v["velocity"]] for v in m["objects"].values()],
            m["robot"]["q"],
            m["cameras"]["wrist"]["T"].ravel(),
            np.array([m["tick"], m["time_s"], m["robot"]["gap_m"]]),
        ]
    )


def test(engine):
    cfg = Config(
        engine=engine, hz=20, physics_hz=240, quality="off", seed=991, cameras=("wrist", "left")
    )
    assert "mj" in qualities("mujoco") and "mj" not in qualities("isaac")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "preset.json"
        seed = Config(
            engine=engine, cameras="left", objects=(block("test", pose=table_pose(0.2, 0, 0.24)),)
        )
        seed.save(path)
        got = Config.load(path, hz=30)
        assert got.hz == 30 and got.cameras == ("left",) and got.engine == engine
        near(seed.objects[0]["pose"], got.objects[0]["pose"])
    task = BoxTime()
    cmd = PoseNumbers()
    res = {}
    with Env(cfg, task, cmd) as e:
        raises(lambda: e.step(), RuntimeError)
        o, i = e.reset()
        assert (
            "objects" not in o
            and "contacts" not in o
            and len(i["objects"]) == 3
            and len(i["links"]) > 0
            and i["substeps"] == 12
        )
        pos = i["objects"]["A"]["pose"].copy()
        i["objects"]["A"]["pose"][1, 3] += 1.0
        assert np.array_equal(e.diagnostics()["objects"]["A"]["pose"], pos)
        for j in range(7):
            o, r, t, l, i = e.step(j)
            assert not t and not l and i["time_s"] == (j + 1) / 20 and o["tick"] == (j + 1) * 12
        a = vector(e)
        snapshot = e.state()
        assert snapshot["adapter"]["seen"] == 7 and snapshot["task"]["counter"] == 7 and not e.render()
        dst = RESULT / ("resume-" + engine + ".episode")
        sha = e.save(dst)
        b = load_state(dst)
        assert np.array_equal(b["q"], snapshot["q"])

        def end():
            values = []
            for j in range(12):
                o, r, t, l, i = e.step(3 if j < 3 else None)
                assert not t and l == (j == 11) and i["task"]["trial"] == 8 + j and i["seed"] == 991
                assert cmd.seen == 7 + min(3, j + 1)
                values.append(np.r_[vector(e), r, i["task"]["tie"], i["task"]["contact"]])
            return np.array(values)

        target = end()
        other = e.reset(seed=449)[1]["objects"]["A"]["pose"]
        assert np.linalg.norm(other[:3, 3] - pos[:3, 3]) > 0.001
        e.restore(snapshot)
        near(a, vector(e))
        x = end()
        e.reset(options={"state": dst})
        near(a, vector(e))
        y = end()
        near(x, target)
        near(y, target)
        assert len(e.state()["commands"]) < 19 and e.state()["tick"] == 228
        e.reset()
        near(pos, e.diagnostics()["objects"]["A"]["pose"])
        res.update(
            sha256=sha,
            bytes=dst.stat().st_size,
            replay=max(float(abs(z - target).max()) for z in (x, y)),
            repeat_frames=len(x),
            duration_s=0.95,
            rate=20,
        )
        raises(lambda: e.reset(seed=7, options={"state": b}))
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "cut"
            bad.write_bytes(dst.read_bytes()[:-3])
            raises(lambda: e.restore(bad))
    e.close()
    raises(lambda: e.render(), RuntimeError)
    raises(lambda: e.reset(), RuntimeError)
    with Env(cfg, BoxTime(), PoseNumbers()) as e:
        e.restore(dst)
        near(vector(e), a)
        res.update(new_environment_error=float(abs(vector(e) - a).max()))
    with Env(
        Config(engine=engine, robot=False, cameras=("left",), quality="off", physics_hz=120, hz=30)
    ) as e:
        o, i = e.reset()
        assert (
            i["robot"] is None
            and not i["links"]
            and "q" not in o
            and not i["objects"]
            and e.stand_clearances() == []
        )
        raises(lambda: e.step(dict(pre=10)))
        raises(lambda: e.render("right"))
        A = mat([-0.021, 0.04, 0.021])
        old = i["cameras"]["left"]["T"]
        for j in range(15):
            o, r, t, l, i = e.step({"cameras": {"left": A}} if j == 0 else None)
            assert abs(i["time_s"] - (j + 1) / 30) < 1.0e-10 and i["tick"] == (j + 1) * 4
            near(i["cameras"]["left"]["T"], old @ A)
        s = e.state()
        e.reset()
        e.restore(s)
        near(i["cameras"]["left"]["T"], e.diagnostics()["cameras"]["left"]["T"])
        res.update(empty=True, rate2=30)
        for invalid in [
            dict(q=[0, 1]),
            dict(pre=-1),
            dict(pre=np.nan),
            dict(cameras={"left": np.zeros((4, 4))}),
            dict(objects=[block("A"), block("A")]),
            dict(objects=[sphere(radius=-3.0)]),
            dict(clock=mat()),
        ]:
            raises(lambda: e.reset(options=invalid))
        e.reset()
        assert not e.render()
    print(engine, res)
    write(RESULT / ("contract-" + engine + ".json"), res)


if __name__ == "__main__":
    for e in sys.argv[1:] or ["mujoco", "isaac"]:
        test(e)
