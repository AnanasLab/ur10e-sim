"""Time the last copy of an already CUDA-corrected RGB set on the production ray path.

Run in a private project copy with only two extra diagnostics on the worker class.
The host branch calls the unmodified readback path and receives durable NumPy
arrays. The other branch still executes every render pass, device kernel and
synchronization, but leaves the four corrected arrays in the Kit process.
"""

from pathlib import Path
import numpy as np
import sys


def install():
    from sorbonne.rtx import RTX

    def select(g, host):
        sensor = g.sensor
        if not hasattr(g, "readback_target"):
            g.readback_target = (sensor.out, sensor.host)
        sensor.out, sensor.host = g.readback_target if host else ({}, {})
        return dict(
            pinned=sensor.mailbox is not None, device=str(next(iter(sensor.dst.values())).device)
        )

    def inspect(g):
        return {
            k: x.numpy().reshape(*g.sensor.sizes[k][::-1], 3).copy() for k, x in g.sensor.dst.items()
        }

    RTX.endpoint_select = select
    RTX.endpoint_inspect = inspect


def time_set(output, mode):
    from tests.benchmark import (
        target,
        now,
        Config,
        Env,
        dist,
        state,
        equal,
        plain,
        write,
        EPS_POS,
        EPS_VEL,
        CAMERAS,
    )
    from sorbonne.render import Renderer
    from types import SimpleNamespace
    import csv

    initial, actions = target()
    cfg = Config(engine="isaac", quality="off", seed=1209, led=True, chess=True)
    records = []
    blocks = []
    checks = []
    metadata = {}
    output.mkdir(exist_ok=True, parents=True)
    with Env(cfg) as e:
        e.reset(options=initial)
        r = Renderer(SimpleNamespace(cfg=cfg, quality=mode, led=cfg.led))
        try:
            r.reset(e.specs)
            kit = r.device.kit

            def shot():
                start = now()
                _, pixels, times = r.capture(e.links, e.cams, e.truth["objects"])
                times["ready"] = (now() - start) * 1.0e-9
                return pixels, times

            metadata = kit.call("gfx_endpoint_select", True)
            assert metadata["device"] == "cuda:0"
            print("production", mode, metadata, flush=True)
            shot()
            e.step(actions[0])
            shot()
            for kind, commands in [("static", [None] * 15), ("motion", actions)]:
                reference = None
                # Six adjacent pairs, reversed in every other pair to control for drift.
                for pair in range(6):
                    for host in (True, False) if pair % 2 == 0 else (False, True):
                        label = "host" if host else "kit_cuda"
                        kit.call("gfx_endpoint_select", host)
                        e.reset(options=initial)
                        shot()
                        for _ in range(4):
                            e.step()
                            shot()
                        outputs = []
                        start = now()
                        for cmd in commands:
                            t = now()
                            *_, info = e.step(cmd)
                            pixels, cost = shot()
                            dt = (now() - t) * 1.0e-6
                            outputs.append((info, pixels, cost, dt))
                        wall = (now() - start) * 1.0e-6
                        truth = [state(x[0]) for x in outputs]
                        if reference is None:
                            reference = truth
                        error = equal(truth, reference)
                        assert error["pose_max"] < EPS_POS and error["velocity_max"] < EPS_VEL
                        for j, (info, pixels, cost, dt) in enumerate(outputs):
                            assert len(pixels) == (4 if host else 0)
                            assert (
                                info["frame_id"] == j + 5
                                and info["tick"] == 16 * (j + 5)
                                and info["contacts"]
                            )
                            records.append(
                                dict(
                                    kind=kind,
                                    endpoint=label,
                                    pair=pair,
                                    frame=j + 1,
                                    step=dt,
                                    physics=info["timings_s"]["physics"] * 1000,
                                    **{
                                        k: 1000 * cost.get(k, 0)
                                        for k in (
                                            "update",
                                            "render",
                                            "annotator",
                                            "read",
                                            "rgb",
                                            "device_to_host",
                                            "mailbox",
                                            "ready",
                                        )
                                    },
                                )
                            )
                        blocks.append(dict(kind=kind, pair=pair, endpoint=label, wall_ms=wall, **error))
                        # Outside timing: compare every last image to its source pinhole and to the public buffer.
                        dev = kit.call("gfx_endpoint_inspect")
                        raw = r.pinholes()
                        assert set(raw) == set(dev) == set(CAMERAS)
                        for k in CAMERAS:
                            want = r.responses[k](np.ascontiguousarray(raw[k]), None)
                            v = dev[k]
                            if host:
                                assert np.array_equal(v, outputs[-1][1][k])
                            diff = np.abs(want.astype("i2") - v)
                            assert (
                                v.dtype == np.uint8
                                and v.shape == want.shape
                                and v.std() > 8
                                and diff.mean() < 0.03
                            )
                            checks.append(
                                dict(
                                    kind=kind,
                                    pair=pair,
                                    endpoint=label,
                                    camera=k,
                                    mean=float(diff.mean()),
                                    max=int(diff.max()),
                                    different=int(np.count_nonzero(diff)),
                                    count=int(v.size),
                                )
                            )
                        print(
                            kind,
                            pair,
                            label,
                            round(wall, 2),
                            round(np.median([t[-1] for t in outputs]), 3),
                            flush=True,
                        )
        finally:
            if metadata:
                kit.call("gfx_endpoint_select", True)
            r.close()
    metrics = []
    delta = {}
    for kind in ("static", "motion"):
        times = {}
        for endpoint in ("host", "kit_cuda"):
            pick = lambda row: row["kind"] == kind and row["endpoint"] == endpoint
            data = [x for x in records if pick(x)]
            assert len(data) == 90
            times[endpoint] = np.array([x["wall_ms"] for x in blocks if pick(x)])
            row = dict(
                mode=mode,
                kind=kind,
                endpoint=endpoint,
                n=90,
                blocks=len(times[endpoint]),
                median15=float(np.median(times[endpoint])),
                steps_ok=sum(x["step"] <= 1000 / 15 for x in data),
            )
            for key in (
                "step",
                "ready",
                "physics",
                "render",
                "rgb",
                "annotator",
                "device_to_host",
                "mailbox",
            ):
                for stat, v in dist([x[key] for x in data]).items():
                    if stat in ("p50", "p95"):
                        row[key + "_" + stat] = v
            metrics.append(row)
        gain = (times["host"] - times["kit_cuda"]) / 15
        delta[kind] = dict(paired_ms=gain, median_ms=np.median(gain), cuda_faster=np.sum(gain > 0))
    assert len(records) == 360 and len(blocks) == 24 and len(checks) == 96
    write(
        output / "comparison.json",
        plain(dict(metadata=metadata, blocks=blocks, checks=checks, metrics=metrics, benefit=delta)),
    )
    for key, rows in [("times", records), ("endpoints", metrics)]:
        with (output / (key + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(plain(delta))


def run():
    from tools.devices import isolated, execute
    from sorbonne.paths import RESULT

    mode = "rtx-speed"
    d = isolated("last-copy", "cpu")
    f = d / "sorbonne/rtx.py"
    with f.open("a") as w:
        w.write(
            "\nfrom tools.compare_endpoint import install as _install_endpoints\n_install_endpoints()\n"
        )
    execute(d, ["tools.compare_endpoint", str(RESULT / "speed/endpoints"), mode])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        time_set(Path(sys.argv[1]), sys.argv[2])
