"""Vary the substep impact phase independently of wall position for a small fast sphere."""

from tests.penetration import *
import math, csv

D = RESULT / "phase-grid"
FREQ = (240, 360, 480, 600, 720, 960)


def once(env, sites, radius, speed, offset, angle):
    rate = env.cfg.physics_hz
    objs = []
    data = {}
    nvec = []
    xyz = []
    v = speed * math.cos(math.radians(angle))
    vt = speed * math.sin(math.radians(angle))
    for j, c in enumerate(sites):
        name = "s" + str(j)
        n = c["n"]
        p = c["p"]
        tangent = table_pose()[:3, 1 - c["axis"]]
        initial = radius + 0.001 + offset * 0.009
        vector = -v * n + vt * tangent
        objs.append(
            sphere(
                name, p + n * initial, radius=radius, mass=0.0015, velocity=np.r_[vector, 0.0, 0.0, 0.0]
            )
        )
        nvec.append(n)
        xyz.append(p)
        data[name] = dict(
            part=c["key"],
            r_mm=1e3 * radius,
            speed=speed,
            initial=initial,
            u=c["u"],
            z=c["z"],
            offset=offset,
            angle=angle,
            phase=((initial - radius) * rate / v) % 1,
            first=None,
            positive_normal=False,
            others=False,
            wrong_side=False,
            first_normal_dot=None,
        )
    nvec = np.stack(nvec)
    xyz = np.stack(xyz)
    env.reset(options={"objects": objs})
    history = []
    # Exactly 1/20 s for every integration rate. Test positions avoid corners
    # where a tangential encounter with a second side could be a valid contact.
    for tick in range(1, 1 + rate // 20):
        *_, i = env.step()
        for h in i["contacts"]:
            a, b = h["a"], h["b"]
            for name, other, sgn in [(a, b, -1), (b, a, 1)]:
                if name not in data:
                    continue
                q = data[name]
                if q["part"] != other:
                    if not q["others"]:
                        q["others"] = {}
                    q["others"].setdefault(other, tick)
                    continue
                dot = float(sgn * h["normal"] @ nvec[int(name[1:])])
                if q["first"] is None:
                    q.update(first=tick, positive_normal=(dot > 0.25), first_normal_dot=dot)
                if dot < -0.25:
                    q["wrong_side"] = True
        coords = np.array([i["objects"][name]["pose"][:3, 3] for name in data])
        history.append(1000 * ((nvec * (coords - xyz)).sum(1) - radius))
    hist = np.stack(history)
    low = np.min(hist, axis=0)
    for j, q in enumerate(data.values()):
        q.update(final_mm=float(hist[-1, j]), min_gap_mm=float(low[j]))
    return list(data.values())


def run(engine, rate):
    D.mkdir(parents=True, exist_ok=True)
    file = D / f"{engine}-{rate}.json"
    if file.exists():
        return
    s = list(cases())
    interior = [c for c in s if abs(c["u"]) <= 0.55]
    assert len(interior) == 60
    with Env(Config(engine=engine, robot=False, cameras=(), physics_hz=rate, hz=rate)) as env:
        original = []
        for r in (0.003, 0.008, 0.013):
            for speed in (0.10, 0.38, 0.69, 1.0, 1.5, 2.1):
                original.extend(swept(env, s, r, speed))
        allrows = []
        for angle in [0, -30, 30]:
            for offset in np.arange(12) / 12:
                allrows.extend(once(env, interior, 0.003, 2.1, offset, angle))
        events = [
            (t["part"], key, u < (t["first"] or 10000))
            for t in allrows
            if t["others"]
            for key, u in t["others"].items()
        ]
        if events:
            from collections import Counter

            print("other contacts", Counter(events).most_common(10), flush=True)
        stats = [group(engine, rate, "original", original), group(engine, rate, "phase", allrows)]
        print(stats, flush=True)
        write(file, plain(dict(engine=engine, hz=rate, original=original, trials=allrows, stats=stats)))


def group(e, r, tag, items):
    bad = sum(i["final_mm"] < -6.5 for i in items)
    affected = [i for i in items if i.get("others")]
    before = sum(min(i["others"].values()) < (i["first"] or 10000) for i in affected)
    shared = sum(any(o.startswith("s") and o[1:].isdigit() for o in i["others"]) for i in affected)

    # These are distances normal to the surveyed planes, not a ray test
    # through a CAD hole. The outer envelope includes the backing sheets.
    def exterior(s, k):
        width = 11.5 if s["part"].startswith("Clear") else 7.0
        return s[k] + 2 * s["r_mm"] + width < -0.01

    return dict(
        engine=e,
        rate=r,
        test=tag,
        total=len(items),
        crossed_inner=sum(i["min_gap_mm"] < -i["r_mm"] for i in items),
        max_penetration_mm=max(0.0, -min(i["min_gap_mm"] for i in items)),
        past_outer_any=sum(exterior(t, "min_gap_mm") for t in items),
        past_outer_final=sum(exterior(t, "final_mm") for t in items),
        after_or_simultaneous=len(affected) - before,
        before_target=before,
        other_spheres=shared,
        escaped=bad,
        no_hit=sum(i["first"] is None for i in items),
        first_inward=sum(i["positive_normal"] for i in items),
        min_gap_mm=min(i["min_gap_mm"] for i in items),
        min_final_mm=min(i["final_mm"] for i in items),
        fraction=bad / len(items),
    )


def aggregate():
    report = RESULT / "report"
    report.mkdir(exist_ok=True, parents=True)
    rows = []
    for e in ("mujoco", "isaac"):
        for rate in FREQ:
            p = read(D / f"{e}-{rate}.json")
            original = group(e, rate, "original", p["original"])
            moved = group(e, rate, "phase", p["trials"])
            assert moved["other_spheres"] == moved["before_target"] == 0, (e, rate, moved)
            if rate == 960:
                assert not moved["crossed_inner"] and not original["crossed_inner"]
            rows.extend([original, moved])
            assert [s["total"] for s in p["stats"]] == [1512, 2160]
            for angle in [0, -30, 30]:
                rows.append(
                    group(
                        e, rate, "angle" + str(angle), [v for v in p["trials"] if v["angle"] == angle]
                    )
                )
    with (report / "phase-grid.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    print(
        [
            (r["engine"], r["rate"], r["test"], r["escaped"], r["total"] - r["first_inward"])
            for r in rows
            if r["test"] in ("phase", "original")
        ]
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        aggregate()
    else:
        run(sys.argv[1], int(sys.argv[2]))
