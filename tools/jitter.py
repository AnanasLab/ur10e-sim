"""Distinguish sensor, solver, transfer and GC delays on the same poses."""

from sorbonne import *
from sorbonne.paths import *
from tools.jitter_probe import enable, clock
import numpy as np
import sys, csv, os, psutil


def main(tag, mode, count):
    d = RESULT / "speed" / "jitter" / tag
    os.environ["SORBONNE_PROFILE_STEPS"] = str(d)
    f = enable("agent")
    rows = read(RESULT / "motion" / "003656" / "sequence.json")["rows"]
    opt = read(RESULT / "cases" / "003656" / "case.json")["placement"]
    opt.update(q=rows[0]["q"], pre=rows[0]["pre"])
    actions = [dict(q=r["q"], pre=r["pre"]) for r in rows[1:] + rows[-2::-1]]
    if os.environ.get("SORBONNE_JITTER_CCD"):
        # Limit the private workers only, prior to initializing their thread pools.
        from sorbonne.kit import Kit

        original = Kit.__init__

        def local_start(self, cfg, render=False, low_latency=False):
            old = os.sched_getaffinity(0)
            lo = 0 if render else 8
            allowed = {i for i in old if lo <= i % 16 < lo + 8}
            try:
                os.sched_setaffinity(0, allowed)
                return original(self, cfg, render, low_latency)
            finally:
                os.sched_setaffinity(0, old)

        Kit.__init__ = local_start
    cfg = Config(engine="isaac", quality=mode, seed=1209, led=True, chess=True)
    costs = []
    with Env(cfg) as e, (d / "trace.csv").open("w", newline="") as f:
        e.reset(options=opt)
        if "SORBONNE_JITTER_RAYS" in os.environ:
            e.renderer.device.kit.call(
                "gfx_bounces",
                int(os.environ["SORBONNE_JITTER_RAYS"]),
                int(os.environ["SORBONNE_JITTER_SPEC"]),
                True,
            )
        for i in range(60):
            e.step(actions[i % 30])
        for i in range(count):
            t = clock()
            _, _, _, _, info = e.step(actions[i % 30])
            end = clock()
            record = dict(
                i=i,
                t0=t,
                t1=end,
                full=(end - t) * 1000,
                **{k: x * 1000 for k, x in info["timings_s"].items()},
            )
            if not costs:
                writer = csv.DictWriter(f, fieldnames=record)
                writer.writeheader()
            costs.append(record)
            writer.writerow(record)
            if (i + 1) % 450 == 0:
                f.flush()
                print(
                    i + 1,
                    np.round(np.percentile([v["full"] for v in costs], [50, 95, 99, 100]), 3),
                    flush=True,
                )
    assess(tag)


def assess(tag):
    d = RESULT / "speed" / "jitter" / tag
    costs = [{k: float(v) for k, v in x.items()} for x in csv.DictReader(open(d / "trace.csv"))]
    f = np.array([v["full"] for v in costs])
    pauses = [
        json.loads(line)
        for p in d.glob("*.jsonl")
        for line in p.read_text().splitlines()
        if line.strip()
    ]
    slow = []
    for r in costs:
        if r["full"] < 70:
            continue
        overlaps = [
            dict(p, ms=round(1.0e3 * (p["t1"] - p["t0"]), 2))
            for p in pauses
            if r["t0"] < p["t1"] and r["t1"] > p["t0"]
        ]
        slow.append(dict(r, pauses=overlaps))
    sec = f[: len(f) // 15 * 15].reshape(-1, 15).sum(1)
    report = dict(
        count=len(f),
        p=np.percentile(f, [50, 95, 99, 100]).tolist(),
        within=int((f < 1000 / 15).sum()),
        loops=int((sec < 1000).sum()),
        total=len(sec),
        slow=slow,
    )
    write(d / "summary.json", report)
    for x in sorted(slow, key=lambda v: v["full"], reverse=True)[:8]:
        print(
            "slow",
            int(x["i"]),
            np.round(
                [
                    x.get(k, 0)
                    for k in (
                        "full",
                        "physics",
                        "acquire",
                        "update",
                        "render",
                        "read",
                        "rgb",
                        "thread",
                        "process",
                        "ticks",
                    )
                ],
                2,
            ),
            [(q["role"], q["gc"], q["ms"]) for q in x["pauses"]],
        )
    print(
        {k: v for k, v in report.items() if k != "slow"},
        "over70",
        len(slow),
        "overlap",
        sum(bool(x["pauses"]) for x in slow),
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        assess(sys.argv[1])
    else:
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
