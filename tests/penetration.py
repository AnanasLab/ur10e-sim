"""Static and swept sub-mm contact tests. No camera or policy involved."""

from tests.zone import *
from scipy.spatial import cKDTree


def cases():
    for k, key in enumerate(("guard_near", "guard_far", "Clear_span_outside", "Clear_span_robot")):
        axis = int(k >= 2)
        sign = (-1) ** k
        n = table_pose()[:3, :3] @ (np.eye(3)[axis] * (sign * np.sqrt(35) / 6) + [0.0, 0.0, 1.0 / 6])
        a = np.vstack([g["vertices"] for g in STAND[key]])
        d = np.max(a @ n)
        for z in (0.037, 0.111, 0.169):
            for u in (-0.918, -0.55, -0.24, 0.0, 0.24, 0.55, 0.918):
                # Respect the sampled position of the inside face at each z.
                bounds = inside_limits(z)
                x = np.zeros(3)
                x[axis] = bounds[2 * (k % 2) + axis]
                x[1 - axis] = u * bounds[3 - axis]
                x[2] = z
                p = at_table(*x)
                p += n * (d - n @ p)
                yield dict(key=key, axis=axis, n=n, p=p, z=z, u=u)


def probe(e, site, key, radius, locations):
    for separation in locations:
        candidates = []
        for j, c in enumerate(site):
            p = c["p"] + c["n"] * separation
            candidates.append(sphere("p" + str(j), p, radius=radius, mass=0.0007))
        _, a = e.reset(options={"objects": candidates})
        *_, b = e.step()
        i = a if e.cfg.engine == "mujoco" else b
        for j, c in enumerate(site):
            name = candidates[j]["name"]
            contacts = [h for h in i["contacts"] if set((h["a"], h["b"])) == {name, c["key"]}]
            hit = min(contacts, key=lambda h: h["separation"], default=None)
            yield dict(
                type=key,
                r_mm=radius * 1e3,
                z=c["z"],
                u=c["u"],
                part=c["key"],
                centre_mm=separation * 1e3,
                count=len(contacts),
                actual_mm=hit["separation"] * 1e3 if hit else None,
                expected_mm=(separation - radius) * 1e3,
                normal_score=float(hit["normal"] @ c["n"] * (1 if hit["b"] == name else -1))
                if hit
                else None,
            )


def swept(e, sites, radius, speed):
    q = []
    data = {}
    for j, c in enumerate(sites):
        name = "r" + str(j)
        n = c["n"]
        p = c["p"]
        initial = radius + 0.001 + 0.004 * (j % 7) / 6
        q.append(
            sphere(
                name,
                p + n * initial,
                radius=radius,
                mass=0.0015,
                velocity=np.r_[-speed * n, 0.0, 0.0, 0.0],
            )
        )
        data[name] = dict(
            part=c["key"],
            r_mm=1e3 * radius,
            speed=speed,
            initial=initial,
            u=c["u"],
            z=c["z"],
            min_gap_mm=1e3 * (initial - radius),
            first=None,
            positive_normal=False,
        )
    e.reset(options={"objects": q})
    # Keep elapsed time and starting offsets identical at each solver rate.
    for tick in range(1, 1 + round(e.cfg.physics_hz / 12)):
        *_, i = e.step()
        hits = {}
        for h in i["contacts"]:
            a, b = h["a"], h["b"]
            if b in data and a == data[b]["part"]:
                hits[b] = h["normal"]
            if a in data and b == data[a]["part"]:
                hits[a] = -h["normal"]
        for c, (name, u) in zip(sites, data.items()):
            o = i["objects"][name]
            pos = o["pose"][:3, 3]
            u["min_gap_mm"] = min(u["min_gap_mm"], float(((pos - c["p"]) @ c["n"] - radius) * 1e3))
            if name in hits and u["first"] is None:
                u["first"] = tick
                u["positive_normal"] = bool(hits[name] @ c["n"] > 0.25)
            u["final_mm"] = float(((pos - c["p"]) @ c["n"] - radius) * 1e3)
    return list(data.values())


def run(engine, tag="baseline", quick=False, rate=240):
    D = RESULT / "penetration" / tag
    D.mkdir(exist_ok=True, parents=True)
    s = list(cases())
    with Env(Config(engine=engine, robot=False, cameras=(), physics_hz=rate, hz=rate)) as env:
        positions = np.array([1.13, 0.77, 0.24, 0.02, 0.001, 0.0, -0.001, -0.02, -0.24, -0.77]) * 1e-3
        stat = list(probe(env, s, "static", 0.0009, positions))
        for d in np.unique(np.round([a["centre_mm"] for a in stat], 5)):
            g = [a for a in stat if abs(a["centre_mm"] - d) < 1e-6]
            t = [a for a in g if a["count"]]
            err = [abs(a["actual_mm"] - a["expected_mm"]) for a in t]
            print(
                "static",
                engine,
                d,
                len(t),
                sum(a["normal_score"] > 0.95 for a in t),
                len(g),
                round(max(err, default=0), 6),
                flush=True,
            )
        sweep = []
        for r in [0.003] if quick else [0.003, 0.008, 0.013]:
            for speed in [0.38, 1.5] if quick else [0.10, 0.38, 0.69, 1.0, 1.5, 2.1]:
                trial = swept(env, s, r, speed)
                print(
                    "sweep",
                    engine,
                    r,
                    speed,
                    sum(a["first"] is not None for a in trial),
                    sum(a["positive_normal"] for a in trial),
                    len(trial),
                    round(min(a["min_gap_mm"] for a in trial), 4),
                    round(min(a["final_mm"] for a in trial), 4),
                    flush=True,
                )
                sweep.extend(trial)
        write(D / (engine + ".json"), plain(dict(static=stat, motion=sweep, solver_hz=rate)))


if __name__ == "__main__":
    run(
        sys.argv[1],
        sys.argv[2] if len(sys.argv) > 2 else "baseline",
        "--quick" in sys.argv,
        int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 240,
    )
