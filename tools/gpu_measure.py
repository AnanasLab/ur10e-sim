"""Measure CPU consumption versus completion of four full, corrected Kit-local CUDA arrays."""

from tests.benchmark import *
from sorbonne.render import CameraResponse, Ray
from sorbonne.optics import Response
from tools.devices import sensor_stage


def profile(out, endpoint, mode, limit):
    initial, actions = target()
    cfg = Config(engine="isaac", quality="off", seed=1209, led=True, chess=True)
    label = mode + "-on"
    cal = read(RESULT / "fit" / "optics" / label / "chosen.json")
    lut = read(ART / "response" / (label + ".json"))
    params = {}
    host = {}
    for k in CAMERAS:
        fn = CameraResponse(k)
        fn.lut = np.ascontiguousarray(lut[k], dtype=np.uint8)
        f = Response(fn, cal[k]) if k in cal else fn
        host[k] = f
        w, h = RIG[k]["size"]
        params[k] = (
            f.xy if f.xy.size else np.indices((h, w), "f")[::-1].transpose(1, 2, 0),
            f.lut,
            getattr(f, "p", np.zeros(12, "f")),
        )
    cuda = endpoint == "cuda"
    report = dict(
        endpoint=endpoint,
        mode=mode,
        calibrated=list(cal),
        cfg=asdict(cfg),
        results={},
        checks=[],
        hardware={},
        memory=[],
    )
    with Env(cfg) as e:
        ray = Ray(cfg, mode, True)
        try:
            e.reset(options=initial)
            ray.reset(e.specs)
            kit = ray.kit
            print("render", kit.log, "dynamics", e.client.log, flush=True)
            if cuda:
                report["hardware"] = kit.call("gfx_setup_dev", params)
            cache = []

            def snap():
                t = now()
                args = e.links, e.cams, e.truth["objects"]
                if cuda:
                    cost = kit.call("gfx_capture_dev", *args)
                else:
                    raw, cost = ray.capture(*args)
                    t1 = now()
                    obs = {k: host[k](v, None) for k, v in raw.items()}
                    cost["rgb"] = (now() - t1) * 1.0e-9
                    cache.append((obs, raw))
                    if len(cache) > 15:
                        cache.pop(0)
                cost["ready"] = (now() - t) * 1.0e-9
                return cost

            def verify(tag):
                if cuda:
                    frames = kit.call("gfx_check_dev")
                    checked = {}
                    for k, (raw, value, meta) in frames.items():
                        want = host[k](raw, None)
                        err = np.abs(want.astype("i2") - value)
                        checked[k] = dict(
                            meta,
                            mean=float(err.mean()),
                            max=int(err.max()),
                            count=int((err > 0).sum()),
                            std=float(value.std()),
                            shape_out=value.shape,
                        )
                        assert err.mean() < 0.03 and value.std() > 10, checked[k]
                        np.save(out / (tag + "-" + k + ".npy"), value)
                    report["checks"].append(dict(name=tag, data=checked))
                else:
                    for k, value in cache[-1][0].items():
                        np.save(out / (tag + "-" + k + ".npy"), value)

            snap()
            verify("start")
            e.step(actions[0])
            snap()
            rows = []
            states = []
            for kind in ["static", "motion"]:
                for j in range(3):
                    e.reset(options=initial)
                    snap()
                    for i in range(4):
                        e.step(None)
                        snap()
                    data = []
                    start = now()
                    for a in actions if kind == "motion" else [None] * 15:
                        t = now()
                        *_, info = e.step(a)
                        frame = snap()
                        dt = (now() - t) * 1.0e-9
                        data.append((info, dict(frame, step=dt, physics=info["timings_s"]["physics"])))
                    dt = (now() - start) / 1e6
                    states.append([state(p) for p, b in data])
                    assert data[-1][0]["tick"] == 16 * 19
                    rows.extend(
                        dict(
                            kind=kind,
                            iteration=j,
                            loop=dt,
                            tick=a["tick"],
                            contacts=len(a["contacts"]),
                            **{k: v * 1000 for k, v in b.items()},
                        )
                        for a, b in data
                    )
                    if j == 2:
                        verify(kind)
                    report["memory"].append(mem())
                g = [v for v in rows if v["kind"] == kind]
                stats = {
                    a: dist([r[a] for r in g])
                    for a in (
                        "physics",
                        "update",
                        "render",
                        "read",
                        "rgb",
                        "ready",
                        "step",
                        "contacts",
                        "loop",
                    )
                }
                stats.update(success=sum(r["step"] <= 1000 / 15 for r in g), n=len(g))
                report["results"][kind] = stats
                print(
                    "RESULT",
                    kind,
                    endpoint,
                    mode,
                    {
                        a: np.round([s["p50"], s["p95"]], 3).tolist()
                        for a, s in stats.items()
                        if isinstance(s, dict)
                    },
                    flush=True,
                )
            np.save(out / "trajectory.npy", np.asarray(states))
            write(out / "results.json", plain(report))
            with (out / "times.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
        finally:
            ray.close()


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for spec in sys.argv[2:]:
            label, solver, endpoint, mode = spec.split("/")
            sensor_stage(label, solver, endpoint, mode, 15)
    else:
        profile(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]))
