"""Independent motion with lighting on and off on the two non-calibration games.
Time is measured elsewhere (003656). Use every recorded pose, not a resampled still."""

from tests.benchmark import *
from tools.scenarios import case
from tools.masks import shots, save, public
import json

CLIPS = ("001548", "212636")
D = RESULT / "transfer"


def register():
    D.mkdir(parents=True, exist_ok=True)
    for clip in CLIPS:
        for s in shots(clip):
            if s[0].startswith("move-"):
                save(public(s), False)
    write(D / "series.json", list(CLIPS))


def runclip(engine, mode, clip):
    d = D / clip / engine / mode
    if (d / "verified.json").exists():
        return
    d.mkdir(exist_ok=True, parents=True)
    ref = case(clip)
    assert bool(ref["led"]) == (clip == "001548")
    rows = read(RESULT / "motion" / clip / "sequence.json")["rows"]
    assert len(rows) == 16
    actions = [dict(q=r["q"], pre=r["pre"]) for r in rows]
    cfg = Config(engine=engine, quality=mode, seed=1209, led=ref["led"], chess=True)
    with Env(cfg) as e:
        o, i = e.reset(options=dict(ref["placement"], **actions[0]))
        for _ in range(4):
            o, _, _, _, i = e.step()
        path = []
        contacts = []
        thumbs = {}
        for j, cmd in enumerate(actions):
            if j:
                o, _, _, _, i = e.step(cmd)
            assert o["tick"] == 16 * (j + 4) and o["frame_id"] == j + 4
            np.testing.assert_array_equal(o["q"], cmd["q"])
            path.append(state(i))
            contacts.append(len(i["contacts"]))
            assert contacts[-1] > 0 and len(i["objects"]) == 34
            if mode != "off":
                raw = e.render(raw=True)
                for k in CAMERAS:
                    assert o["rgb"][k].shape == (RIG[k]["size"][1], RIG[k]["size"][0], 3)
                    assert raw[k].shape == o["rgb"][k].shape and float(raw[k].std()) > 9
                    assert o["frames"][k]["tick"] == o["tick"]
                    thumbs.setdefault(k, []).append(o["rgb"][k][::10, ::10].astype("f"))
                snaps(d, j, o, raw, i)
    path = np.stack(path)
    np.save(d / "state.npy", path)
    err = equal(path, np.load(d.parent / "off/state.npy")) if mode != "off" else None
    diffs = {k: float(np.mean(abs(arr[0] - arr[-1]))) for k, arr in thumbs.items()}
    if err:
        assert err["pose_max"] < EPS_POS and err["velocity_max"] < EPS_VEL
        assert min(diffs["wrist"], diffs["shoulder_down"]) > 1.5, diffs
    report = dict(
        engine=engine,
        mode=mode,
        clip=clip,
        led=ref["led"],
        seed=1209,
        poses=len(path),
        contacts=contacts,
        delta=err,
        first_last_rgb_mae=diffs,
        initial_tick=64,
        step_ticks=16,
    )
    print(clip, engine, mode, err, diffs, flush=True)
    write(d / "verified.json", plain(report))


def verify():
    from tools.score import modes, tabfile

    rows = []
    for clip in CLIPS:
        for e, m in modes():
            d = D / clip / e / m
            a = read(d / "verified.json")
            assert len(list(d.glob("*.npz"))) == 16 and a["poses"] == 16
            rows.append(
                dict(
                    engine=e,
                    mode=m,
                    clip=clip,
                    led=a["led"],
                    poses=16,
                    **a["delta"],
                    **a["first_last_rgb_mae"],
                )
            )
    tabfile(RESULT / "report/transfer.csv", rows)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        verify()
    elif sys.argv[1] == "register":
        register()
    else:
        for clip in CLIPS:
            runclip(sys.argv[1], sys.argv[2], clip)
