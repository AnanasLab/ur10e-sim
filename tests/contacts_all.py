"""Verify every convex part and replay the recorded pad as an independent dynamic witness."""

from tests.geometry import *
from sorbonne import block, sphere
from sorbonne.cycles import plain
from collections import defaultdict


def corners():
    entries = []
    for k, gs in STAND.items():
        for j, g in enumerate(gs):
            v = np.asarray(g["vertices"])
            point = v.mean(0)
            method = "inside"
            entries.append(dict(key=k, id=j, at=point, name=f"probe_{len(entries)}", method=method))
    return entries


def batches(entries, separation):
    groups = []
    for point in entries:
        for group in groups:
            if all(np.linalg.norm(z["at"] - point["at"]) > separation for z in group):
                group.append(point)
                break
        else:
            groups.append([point])
    return groups


def hulls(e):
    entries = corners()
    groups = batches(entries, 0.0035)
    for group in groups:
        objs = [sphere(v["name"], v["at"], 0.00049, mass=0.0003) for v in group]
        _, init = e.reset(options=dict(objects=objs))
        o, _, _, _, i = e.step()
        for v in group:
            partners = set()
            phase = init if e.cfg.engine == "mujoco" else i
            for c in phase["contacts"]:
                if v["name"] in (c["a"], c["b"]):
                    partners.update(set([c["a"], c["b"]]) - {v["name"]})
            v.update(
                hit=v["key"] in partners,
                partners=sorted(partners),
                reported_at_tick=phase["tick"],
                after=any(set([c["a"], c["b"]]) == {v["name"], v["key"]} for c in i["contacts"]),
            )
    used = defaultdict(list)
    for v in entries:
        used[v["key"]].append(v["hit"])
    print(
        e.cfg.engine,
        "solid",
        len(entries),
        "targets",
        len(groups),
        "batches all",
        sum(v["hit"] for v in entries),
        "pieces",
        sum(map(any, used.values())),
        "of",
        len(used),
    )
    return dict(
        n=len(entries),
        batches=len(groups),
        all_parts=len(used),
        success=sum(v["hit"] for v in entries),
        success_names=sum(map(any, used.values())),
        rows=entries,
    )


def witnesses():
    # A kinematic UR link cannot collide with a static object. Instantiate the exact
    # finger box as a passive free body, preserving the measured pose to check contact.
    rows = read(RESULT / "touch.json")["rows"]
    result = []
    with Env(Config(robot=True, hz=240)) as env:
        for j, q in enumerate(qs):
            o, i = env.reset(options=dict(q=q, pre=255))
            d = env.stand_clearances(0.045)
            for meta in [x for x in rows if x["id"] == j + 1]:
                key = meta["part"]
                r = next(x for x in d if x["part"] == key and x["link"].endswith("_finger_pad"))
                T = i["links"][r["link"]].copy()
                sep = r["separation"]
                n = (r["on_link"] - r["on_stand"]) / sep
                assert 0.99 < np.linalg.norm(n) < 1.01
                for target in [None, -0.0012, 0.0012]:
                    A = T.copy()
                    if target is not None:
                        A[:3, 3] += (target - sep) * n
                    result.append(
                        dict(
                            key=key,
                            id=j + 1,
                            kind=meta["kind"],
                            set="recorded" if target is None else "near" if target < 0 else "far",
                            pad=r["link"],
                            finite_mm=float(sep * 1000),
                            target_mm=float(1000 * (target if target is not None else sep)),
                            T=A,
                            at=A[:3, 3],
                            name="passive_" + str(len(result)),
                        )
                    )
    return result


def pads(e, src):
    rows = [dict(x) for x in src]
    dims = next(g["size"] for k, g in robot_shapes() if "finger_pad" in k)
    groups = batches(rows, 0.079)
    for group in groups:
        objects = [block(v["name"], pose=v["T"], size=dims, mass=0.035) for v in group]
        o, start = e.reset(options={"objects": objects})
        assert o["tick"] == 0
        o, _, _, _, i = e.step()
        assert o["tick"] == 1
        for v in group:
            # MuJoCo reports current contacts after mj_forward, including tick 0.
            # PhysX reports pairs at the start of the first simulate/fetch.
            phase = start if e.cfg.engine == "mujoco" else i
            coll = [c for c in phase["contacts"] if set((c["a"], c["b"])) == {v["key"], v["name"]}]
            v.update(
                reported_at_tick=phase["tick"],
                after=any(set((c["a"], c["b"])) == {v["key"], v["name"]} for c in i["contacts"]),
            )
            v.update(
                hit=bool(coll),
                count=len(coll),
                separation_mm=min([c["separation"] * 1e3 for c in coll], default=None),
                moved_mm=float(np.linalg.norm(i["objects"][v["name"]]["pose"][:3, 3] - v["at"]) * 1000),
            )
            v["prediction"] = bool(v["target_mm"] < 0) if abs(v["target_mm"]) > 0.8 else None
    summary = {}
    for key in ["recorded", "near", "far"]:
        b = [r for r in rows if r["set"] == key]
        decisive = [r for r in b if r["prediction"] is not None]
        bad = [r for r in decisive if r["prediction"] != r["hit"]]
        summary[key] = dict(
            n=len(b),
            contacts=sum(r["hit"] for r in b),
            outside_deadband=len(decisive),
            correct=len(decisive) - len(bad),
        )
        print(
            e.cfg.engine,
            key,
            summary[key],
            [
                (
                    r["id"],
                    r["part"] if "part" in r else r["key"],
                    round(r["target_mm"], 4),
                    r["separation_mm"],
                )
                for r in bad
            ],
        )
    return dict(n=len(rows), batches=len(groups), summary=summary, rows=rows)


def run():
    data = witnesses()
    for engine in sys.argv[1:] or ["mujoco", "isaac"]:
        with Env(Config(engine=engine, hz=240, robot=False, quality="off")) as e:
            a = hulls(e)
            b = pads(e, data)
        write(RESULT / ("occupied-" + engine + ".json"), plain(dict(solid=a, pads=b)))
        assert a["success_names"] == a["all_parts"]


if __name__ == "__main__":
    run()
