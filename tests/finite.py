"""Finite faces vs infinite supporting planes. Trigger no robot motion outside the simulator."""

from tests.geometry import *


def run():
    report = read(RESULT / "touch.json")
    details = []
    worst = 0.0
    with Env(Config(robot=True, hz=240)) as e:
        for i, q in enumerate(qs):
            o, info = e.reset(options={"q": q, "pre": 255})
            near = e.stand_clearances(0.025)
            for record in [r for r in report["rows"] if r["id"] == i + 1]:
                part = record["part"]
                same = [
                    r
                    for r in near
                    if r["part"] == part and ("finger" in r["link"] or "knuckle" in r["link"])
                ]
                d = same[0] if same else None
                if d:
                    details.append(
                        dict(
                            id=i + 1,
                            part=part,
                            link=d["link"],
                            finite_mm=float(d["separation"] * 1e3),
                            on_stand=d["on_stand"].tolist(),
                            on_link=d["on_link"].tolist(),
                            model_mm=record["signed_mm"],
                            kind=record["kind"],
                        )
                    )
                else:
                    details.append(
                        dict(id=i + 1, part=part, link=None, finite_mm=None, kind=record["kind"])
                    )
            assert e.time == 0
    sums = {}
    for kind in ["side", "bottom", "floor", "mid", "corner"]:
        sel = [r for r in details if r["kind"] == kind and r["finite_mm"] is not None]
        sums[kind] = stats([r["finite_mm"] for r in sel])
        print(
            kind,
            len(sel),
            "plane vs finite",
            np.round([r["model_mm"] for r in sel], 2),
            np.round([r["finite_mm"] for r in sel], 2),
        )
    print("side", [r["link"] for r in details if r["kind"] == "side"])
    write(RESULT / "finite.json", dict(stats=sums, rows=details))
    assert len(details) == 48 and not any(r["finite_mm"] is None for r in details)


if __name__ == "__main__":
    run()
