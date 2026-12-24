"""Visible top vs real dynamic contact on the LEAP dial, with both raised sides."""

from sorbonne import *
from sorbonne.model import *
from sorbonne.clock import records
from sorbonne.cycles import plain
from pathlib import Path
import sys
import shapely as sh

D = RESULT / "dial"


def points(up):
    tris = np.vstack([q["data"][:, :3].reshape(-1, 3, 3) for q in records(up)]).astype("d")
    tris[:, :, 2] += 0.020
    a, b, c = tris.transpose(1, 0, 2)
    u = b - a
    v = c - a
    cross = np.cross(u, v)
    for y, xs in [
        (24, [-56, -49, -44, -40, -30, -18, -6, 6, 18, 30, 40, 44, 49, 56]),
        (4, [-42, 0, 42]),
        (43, [-25, 0, 25]),
        (-36.5, [-32, 0, 32]),
    ]:
        for x in xs:
            dx = x * 0.001 - a[:, 0]
            dy = y * 0.001 - a[:, 1]
            det = np.where(abs(cross[:, 2]) > 1e-14, cross[:, 2], np.nan)
            s = (dx * v[:, 1] - dy * v[:, 0]) / det
            t = (dy * u[:, 0] - dx * u[:, 1]) / det
            z = a[:, 2] + s * u[:, 2] + t * v[:, 2]
            ok = (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1.0 + 1e-8)
            assert ok.any(), (x, y)
            j = np.argmax(np.where(ok, z, -np.inf))
            n = cross[j] / np.linalg.norm(cross[j])
            if n[-1] < 0:
                n = -n
            yield np.array([x * 0.001, y * 0.001, z[j]]), n


def audit():
    p = RESULT / "cases"
    results = []
    for f in sorted(p.glob("*/case.json")):
        case = read(f)
        opt = case["placement"]
        C = np.asarray(opt["clock"])
        B = np.asarray(opt["board"])
        W = table_pose()
        from sorbonne.clock import collisions

        raised = "left" if opt.get("clock_pressed", "right") == "right" else "right"
        assert (case.get("pressed") or "right") != raised
        g = collisions()[raised]
        shell = []
        for r in g:
            t = np.linalg.inv(W) @ C @ mat([0, 0, 0.020]) @ shape_pose(r)
            shell.append(np.asarray(r["vertices"]) @ t[:3, :3].T + t[:3, 3])
        v = np.vstack(shell)
        hull = sh.MultiPoint(v[:, :2]).convex_hull
        edges = np.array([[x, y, 0] for x in (-0.21625, 0.21625) for y in (-0.21, 0.21)])
        T = np.linalg.inv(W) @ B
        b = sh.MultiPoint((edges @ T[:3, :3].T + T[:3, 3])[:, :2]).convex_hull
        results.append(
            dict(
                id=case["id"],
                raised=raised,
                gap_board_mm=hull.distance(b) * 1000,
                gap_wall_mm=workspace(0.0, top=0.052).exterior.distance(hull) * 1e3,
                contained=workspace(0.0, top=0.052).covers(hull),
                clock_area_on_board_mm2=hull.intersection(b).area * 1e6,
            )
        )
    if results:
        print(
            "Shell bound",
            min(x["gap_board_mm"] for x in results),
            min(x["gap_wall_mm"] for x in results),
        )
        write(D / "placement.json", results)
        assert all(x["gap_board_mm"] > 0 and x["contained"] for x in results), [
            x for x in results if x["gap_board_mm"] == 0 or not x["contained"]
        ]


def run(engine):
    rows = []
    C = asmat(SCENE["clock"])
    with Env(Config(engine=engine, chess=True, robot=False, cameras=(), hz=240)) as env:
        for pressed in ("right", "left", "right"):
            expected = "right" if pressed == "left" else "left"
            probes = list(points(expected))
            ext = [
                round(float(p[2] * 1.0e3), 3)
                for p, n in probes
                if np.isclose(abs(p[0]), 0.044) and np.isclose(p[1], 0.024)
            ]
            print(engine, expected, "ends", ext, flush=True)
            assert (ext[0] > ext[1]) == (expected == "left") and max(
                abs(np.sort(ext) - [45.0, 51.7])
            ) < 0.04
            for gap_mm in (-0.7, 0.7):
                radius = 0.0011
                objs = []
                for j, (p, n) in enumerate(probes):
                    pos = C[:3, 3] + C[:3, :3] @ (p + (radius + gap_mm * 1e-3) * n)
                    objs.append(sphere(f"probe{j}", pos, radius=radius, mass=0.00045))
                _, a = env.reset(options=dict(clock_pressed=pressed, pieces={}, objects=objs))
                *_, b = env.step()
                frame = a if engine == "mujoco" else b
                for j, (p, n) in enumerate(probes):
                    name = objs[j]["name"]
                    cs = [h for h in frame["contacts"] if {name, "clock"} == {h["a"], h["b"]}]
                    err = min([h["separation"] * 1.0e3 - gap_mm for h in cs], default=None)
                    rows.append(
                        dict(
                            pressed=pressed,
                            raised=expected,
                            point_mm=p * 1000,
                            normal=n,
                            gap_mm=gap_mm,
                            hit=len(cs),
                            delta_mm=err,
                            correct=bool(cs) == (gap_mm < 0),
                        )
                    )
    write(D / (engine + ".json"), plain(rows))
    fail = [v for v in rows if not v["correct"]]
    print(
        engine,
        len(rows) - len(fail),
        "/",
        len(rows),
        "max support deviation",
        max(abs(v["delta_mm"]) for v in rows if v["delta_mm"] is not None),
    )
    assert not fail, fail[:2]


if __name__ == "__main__":
    D.mkdir(exist_ok=True, parents=True)
    for e in sys.argv[1:] or ["mujoco", "isaac"]:
        run(e)
    audit()
