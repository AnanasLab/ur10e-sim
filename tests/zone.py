"""Physical checks of the free-space query inside edges, fillets and clear cut-outs."""

from sorbonne import *
from sorbonne.model import *
from sorbonne.cycles import plain
from pathlib import Path
import shapely as sh
import sys

D = RESULT / "zone"


def points():
    for z in (0.037, 0.111, 0.169):
        a = workspace(z)
        left, bot, right, top = inside_limits(z)
        assert a.geom_type == "Polygon"
        for i in (-1, 1):
            for j in (-1, 1):
                # Nine directions to and along each corner from the centre.
                for ux, uy in [
                    (0.09, 1),
                    (0.52, 1),
                    (0.937, 1),
                    (0.996, 1),
                    (1, 1),
                    (1, 0.982),
                    (1, 0.918),
                    (1, 0.46),
                    (1, 0.12),
                ]:
                    u = np.array([ux * (right if i == 1 else left), uy * (top if j == 1 else bot)])
                    ray = sh.LineString([[0, 0], u * 1.1])
                    cut = ray.intersection(a)
                    r = np.array(cut.coords[-1])
                    centre = a.representative_point()
                    if np.linalg.norm(r) < 0.10:
                        raise ValueError((z, ux, uy, cut.wkt))
                    inner = workspace(z, margin=0.0021)
                    # Half of a 1.8 mm sphere overlaps at the edge. A sphere
                    # moved into the eroded area must have positive clearance.
                    b = ray.intersection(inner)
                    r2 = np.array(b.coords[-1])
                    assert (
                        a.distance(sh.Point(r2)) == 0.0 and a.exterior.distance(sh.Point(r2)) > 0.00209
                    )
                    yield [i, j, ux, uy], z, r, r2


def report():
    D.mkdir(parents=True, exist_ok=True)
    data = []
    for h in sorted(set([0.0, 0.001, 0.005, *np.arange(1, 21) * 0.01, float(WALL_HEIGHT)])):
        x0, y0, x1, y1 = inside_limits(h)
        a = workspace(h)
        b = workspace(h, top=WALL_HEIGHT)
        assert a.is_valid and b.is_valid and b.area <= a.area + 1.0e-7 and a.covers(sh.Point(0.0, 0.0))
        assert np.allclose(a.bounds, [x0, y0, x1, y1], atol=2.0e-6)
        assert 0 < workspace(h, margin=0.02).area < a.area
        profile = dict(
            h_m=h,
            width_m=x1 - x0,
            depth_m=y1 - y0,
            area_m2=a.area,
            nominal_m2=(x1 - x0) * (y1 - y0),
            vertical_free_m2=b.area,
            centre_area_r20_m2=workspace(h, top=WALL_HEIGHT, margin=0.02).area,
            polygon=sh.geometry.mapping(a.simplify(1.0e-6, preserve_topology=True)),
        )
        data.append(profile)
    write(D / "profiles.json", plain(data))
    for k in [
        dict(z=-1.0),
        dict(z=0.5),
        dict(z=0.05, top=0.04),
        dict(margin=-0.1),
        dict(z=float("nan")),
    ]:
        try:
            workspace(**k)
            raise AssertionError(k)
        except ValueError:
            pass
    assert workspace(0.0, margin=0.35).is_empty
    return data


def run(engine):
    allrows = []
    cases = list(points())
    with Env(Config(engine=engine, robot=False, cameras=(), hz=240)) as env:
        for index in (0, 1):
            specs = [
                sphere(
                    "w" + str(k), at_table(*(r if index == 0 else p), z), radius=0.00090, mass=0.0005
                )
                for k, (_, z, r, p) in enumerate(cases)
            ]
            _, a = env.reset(options={"objects": specs})
            *_, b = env.step()
            i = a if engine == "mujoco" else b
            for k, (ray, z, r, p) in enumerate(cases):
                name = specs[k]["name"]
                hits = [c for c in i["contacts"] if name in (c["a"], c["b"])]
                keys = {v for c in hits for v in (c["a"], c["b"]) if v in STAND}
                allrows.append(
                    dict(
                        ray=ray,
                        z=z,
                        edge=r,
                        inset=p,
                        inner=bool(index),
                        touches=sorted(keys),
                        other_hits=len(hits) - len(keys),
                        ok=bool(keys) == (index == 0),
                    )
                )
    write(D / (engine + ".json"), plain(allrows))
    for interior in (False, True):
        group = [a for a in allrows if a["inner"] == interior]
        print(
            engine,
            "inner" if interior else "boundary",
            sum(r["ok"] for r in group),
            len(group),
            sorted({k for r in group for k in r["touches"]}),
        )
    fails = [r for r in allrows if not r["ok"]]
    assert not fails, fails[:2]


if __name__ == "__main__":
    report()
    for e in sys.argv[1:] or ["mujoco", "isaac"]:
        run(e)
