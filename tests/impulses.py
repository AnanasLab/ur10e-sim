"""Replay exceptional first-contact normals in isolation and in the original group."""

from tests.phase import *
from collections import defaultdict


def gather(engine, rate, rows, isolated):
    sites = list(cases())
    pending = defaultdict(list)
    for x in rows:
        key = (x["r_mm"], x["speed"])
        if isolated:
            key = key + (x["part"], x["z"], x["u"])
        pending[key].append(x)
    out = []
    with Env(Config(engine=engine, robot=False, cameras=(), physics_hz=rate, hz=rate)) as env:
        for (r, v, *_), grouped in pending.items():
            objs = []
            follow = []
            for j, c in enumerate(sites):
                match = next(
                    (
                        x
                        for x in grouped
                        if c["key"] == x["part"] and c["u"] == x["u"] and c["z"] == x["z"]
                    ),
                    None,
                )
                if isolated and not match:
                    continue
                n = c["n"]
                p = c["p"]
                initial = 0.001 * r + 0.001 + 0.004 * (j % 7) / 6
                name = "r" + str(j)
                objs.append(
                    sphere(
                        name,
                        p + n * initial,
                        radius=0.001 * r,
                        mass=0.0015,
                        velocity=np.r_[-v * n, 0.0, 0.0, 0.0],
                    )
                )
                if match:
                    follow.append(
                        (name, c, dict(probe=match, scene="alone" if isolated else "batch", events=[]))
                    )
            _, i = env.reset(options={"objects": objs})
            for tick in range(1, rate // 24 + 1):
                *_, i = env.step()
                for name, c, doc in follow:
                    obj = i["objects"][name]
                    contacts = []
                    for h in i["contacts"]:
                        if name not in (h["a"], h["b"]):
                            continue
                        dot = h["normal"] @ c["n"] * (1 if h["b"] == name else -1)
                        contacts.append(
                            dict(
                                part=h["a"] if h["b"] == name else h["b"],
                                dot=dot,
                                normal_N=h["normal_N"],
                                gap_mm=h["separation"] * 1000,
                            )
                        )
                    if contacts or len(doc["events"]) < 4:
                        doc["events"].append(
                            dict(
                                tick=tick,
                                clearance_mm=1000 * (obj["pose"][:3, 3] - c["p"]) @ c["n"] - r,
                                normal_speed=obj["velocity"][:3] @ c["n"],
                                contacts=contacts,
                            )
                        )
            for name, c, doc in follow:
                events = [a for a in doc["events"] if a["contacts"]]
                if not events:
                    raise RuntimeError("No contact")
                z = events[0]
                hits = z["contacts"]
                force = sum(t["normal_N"] for t in hits)
                resultant = sum(t["normal_N"] * t["dot"] for t in hits) / max(1e-8, force)
                doc.update(
                    first_tick=z["tick"],
                    n=len(hits),
                    max_normal=max(t["dot"] for t in hits),
                    min_normal=min(t["dot"] for t in hits),
                    first_normal_weighted=resultant,
                    projected_impulse=sum(
                        x["normal_N"] * x["dot"] for a in events for x in a["contacts"]
                    )
                    / rate,
                )
                out.append(doc)
    return out


def run():
    report = {}
    for e in ("mujoco", "isaac"):
        for r in [480, 600, 720, 960]:
            f = D / f"{e}-{r}.json"
            if not f.exists():
                continue
            bad = [row for row in read(f)["original"] if not row["positive_normal"]]
            if not bad:
                continue
            assert len(bad) < 16
            key = f.stem
            report[key] = gather(e, r, bad, False) + gather(e, r, bad, True)
            print(
                key,
                [
                    (
                        x["n"],
                        round(x["max_normal"], 3),
                        round(x["first_normal_weighted"], 3),
                        round(x["projected_impulse"] * 1000, 3),
                    )
                    for x in report[key]
                ],
                flush=True,
            )
            write(D / "impulses.json", plain(report))


if __name__ == "__main__":
    run()
