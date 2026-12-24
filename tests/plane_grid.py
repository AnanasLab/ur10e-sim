"""Actual dynamic witness contacts against the top surface and inside all four walls."""

from sorbonne import *
from sorbonne.model import *
from sorbonne.cycles import plain
from collections import defaultdict
import sys

D = RESULT / "planes"


def witnesses():
    Q = np.array(TABLE["Q"])
    center = np.array(TABLE["center"])
    tilt = np.arcsin(1 / 6)
    for key, sgn in [
        ("working_surface", [0, 0, 1]),
        ("guard_near", [1, 0, 0]),
        ("guard_far", [-1, 0, 0]),
        ("Clear_span_robot", [0, -1, 0]),
        ("Clear_span_outside", [0, 1, 0]),
    ]:
        v = np.vstack([g["vertices"] for g in STAND[key]])
        a = np.array(sgn)
        n = Q @ a if a[2] else Q @ (np.cos(tilt) * a + [0.0, 0.0, np.sin(tilt)])
        inside = ((v - center) @ n).max()
        across = Q[:, int(a[0] != 0)]
        grid = (
            [-0.18, -0.116, 0.0, 0.116, 0.18]
            if a[0]
            else [-0.56, -0.44, -0.315, -0.235, -0.14, -0.037, 0.037, 0.14, 0.235, 0.315, 0.44, 0.56]
        )
        for x in grid:
            for z in [-0.21, -0.105, 0.0, 0.105, 0.21] if a[2] else [0.042, 0.102, 0.164]:
                pt = center + across * x
                if a[2]:
                    pt = pt + Q[:, 1] * z + inside * n
                else:
                    pt = pt + z * Q[:, 2] + Q @ a * ((inside - z * np.sin(tilt)) / np.cos(tilt))
                yield key, pt, n, x, z


def assess(engine, tag="final", overlap=0.00065):
    D.mkdir(exist_ok=True)
    spec = []
    r = 0.004
    for j, (key, pt, n, x, z) in enumerate(witnesses()):
        name = f"w{j}"
        spec.append((key, name, pt, n, x, z))
    with Env(Config(engine=engine, robot=False, cameras=(), hz=240)) as env:
        probes = [
            sphere(name, pt + n * (r - overlap), radius=r, mass=0.001) for key, name, pt, n, *_ in spec
        ]
        _, a = env.reset(options=dict(objects=probes))
        *_, b = env.step()
        i = a if engine == "mujoco" else b
        rows = []
        for key, name, pt, n, x, z in spec:
            raw = [c for c in i["contacts"] if set((name, key)) == {c["a"], c["b"]}]
            c = min(raw, key=lambda v: v["separation"], default=None)
            rows.append(
                dict(
                    key=key,
                    x=x,
                    z=z,
                    pt=pt,
                    normal=n,
                    hits=len(raw),
                    error_mm=None if c is None else 1000 * (c["separation"] + overlap),
                    angle_deg=None
                    if c is None
                    else float(
                        np.rad2deg(
                            np.arccos(np.clip(c["normal"] @ n * (1 if c["b"] == name else -1), -1, 1))
                        )
                    ),
                )
            )
        result = {}
        for key in dict.fromkeys(v["key"] for v in rows):
            g = [v for v in rows if v["key"] == key]
            valid = [v for v in g if v["hits"]]
            errors = np.array([v["error_mm"] for v in valid])
            angles = np.array([v["angle_deg"] for v in valid])
            result[key] = dict(
                n=len(g),
                contacts=len(valid),
                median=np.median(errors),
                low=np.min(errors),
                high=np.max(errors),
                mae=np.mean(np.abs(errors)),
                normal_max_deg=np.max(angles),
            )
            print(
                engine,
                key,
                len(valid),
                "/",
                len(g),
                np.round(
                    [result[key][n] for n in ("median", "low", "high", "mae", "normal_max_deg")], 6
                ),
            )
        write(
            D / (engine + "-" + tag + ".json"),
            plain(dict(engine=engine, tag=tag, overlap=overlap, summary=result, rows=rows)),
        )
        return result


if __name__ == "__main__":
    assess(*sys.argv[1:])
