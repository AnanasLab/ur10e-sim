"""Replay the same four RGB poses at candidate physical solver increments."""

from tests.benchmark import *
from tools.verification import tab

D = RESULT / "speed/phase-rates"


def trial(engine, rate, threads):
    mode = "rtx-speed"
    name = ("kit" + str(threads)) if threads else "standard"
    where = D / name / f"bench-{rate}"
    for key in ("PHYSICS", "RENDER"):
        var = f"SORBONNE_KIT_{key}_THREADS"
        if threads:
            os.environ[var] = str(threads)
        else:
            os.environ.pop(var, None)
    run(engine, mode, rate=rate, folder=where)


def assemble():
    rows = []
    for f in sorted(D.glob("*/*/*/*/metrics.json")):
        p = read(f)
        eng = p["cfg"]["engine"]
        mode = f.parent.name
        rate = p["cfg"]["physics_hz"]
        assert p["match"]["pose_max"] < EPS_POS and p["match"]["velocity_max"] < EPS_VEL
        for kind, s in p["statistics"].items():
            assert s["n"] == 45
            loops = [v["loop_ms"] for v in p["trial"] if v["kind"] == kind]
            assert len(loops) == 3
            rows.append(
                dict(
                    engine=eng,
                    mode=mode,
                    thread_limit=f.parents[3].name,
                    rate=rate,
                    kind=kind,
                    steps=s["n"],
                    steps_ok=s["step_pass"],
                    p50_ms=s["full"]["p50"],
                    p95_ms=s["full"]["p95"],
                    physics_p50_ms=s["physics"]["p50"],
                    ready_p50_ms=s["ready"]["p50"],
                    sets_under_1s=sum(x <= 1000 for x in loops),
                    groups=len(loops),
                    first_ms=loops[0],
                    second_ms=loops[1],
                    third_ms=loops[2],
                    **p["match"],
                )
            )
    (RESULT / "report").mkdir(exist_ok=True, parents=True)
    tab("phase-rates.csv", rows)
    for x in rows:
        if x["kind"] == "motion" and x["mode"] != "off":
            print(
                x["engine"],
                x["thread_limit"],
                x["rate"],
                round(x["p50_ms"], 2),
                round(x["p95_ms"], 2),
                x["steps_ok"],
                x["sets_under_1s"],
            )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        trial(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    else:
        assemble()
