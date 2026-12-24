"""Evaluate measured FK and test clearances in both solvers via single-tick observations."""

from sorbonne.model import *
from sorbonne import Env
import csv, sys
from scipy.spatial import cKDTree
import trimesh

T = ATLAS / "outputs/PanelAngle"
a = read(T / "plane-regression.json")["planes"]
qs = np.array([json.loads(r)["q_rad"] for r in (T / "panel-points.jsonl").read_text().splitlines()])
cache = np.load(ATLAS / "work/rounded/touch.npz")


def stats(x):
    v = np.asarray(x)
    return dict(
        n=len(v),
        mean=float(v.mean()),
        mae=float(abs(v).mean()),
        rmse=float(np.sqrt((v * v).mean())),
        max_abs=float(abs(v).max()),
        within_3=int((abs(v) <= 3).sum()),
    )


def fk_report():
    poses = fk(qs, 255)
    tools = []
    pads = []
    for k, g in robot_shapes():
        if k not in list(poses)[9:]:
            continue
        X = poses[k] @ shape_pose(g)
        if "vertices" in g:
            v = np.array(g["vertices"])
        else:
            v = np.array(list(itertools.product([-1, 1], repeat=3))) * g["size"] / 2
        world = v @ X[:, :3, :3].transpose(0, 2, 1) + X[:, :3, 3][:, None, :]
        tools.append(world)
        if "pad" in k:
            pads.append(world)
    tools = np.concatenate(tools, 1) * 1000
    pads = np.concatenate(pads, 1) * 1000
    Q = np.asarray(TABLE["Q"])
    c = np.asarray(TABLE["center"]) * 1000
    tipdiff = [cKDTree(p).query(t)[0].max() for p, t in zip(pads, cache["tips"])]
    loc = (pads - poses["tool0"][:, None, :3, 3] * 1000) @ poses["tool0"][:, :3, :3]
    distal = loc[:, :, 2] > loc[:, :, 2].max(1)[:, None] - 0.1
    pads = pads[distal & ((loc[:, :, 0] < -3) | (loc[:, :, 0] > 7))].reshape(len(qs), 4, 3)
    print("tip distances", max(cKDTree(p).query(t)[0].max() for p, t in zip(pads, cache["tips"])))

    def verts(name):
        return np.vstack([p["vertices"] for p in STAND[name]]) * 1000

    rows = []
    control = []
    for w, l in [
        ("table", "working_surface"),
        ("near", "guard_near"),
        ("far", "guard_far"),
        ("outside", "Clear_span_outside"),
        ("robot", "Clear_span_robot"),
    ]:
        v = verts(l)
        n0 = np.array(a[w]["normal"])
        n = (
            Q[:, 2]
            if w == "table"
            else (
                np.array(
                    {"near": [1, 0, 0], "far": [-1, 0, 0], "robot": [0, -1, 0], "outside": [0, 1, 0]}[w]
                )
                * np.sqrt(35)
                + [0, 0, 1]
            )
            @ Q.T
            / 6
        )
        inside = (v @ n).max()
        outer = (v @ n).min()
        for row in a[w]["points"]:
            i = row["ids"][0] - 1
            kind = row["kind"]
            if kind == "corner":
                continue
            if kind == "mid":
                tip = pads[i][np.argmin(pads[i] @ Q[:, 2])]
                e = tip @ n - outer
            else:
                tip = tools[i][np.argmin(tools[i] @ n)]
                e = tip @ n - inside
                control.append(abs(np.min(tools[i] @ n0) - np.min(cache["tools"][i] @ n0)))
            rows.append(
                dict(
                    id=i + 1,
                    part=l,
                    kind=kind,
                    signed_mm=float(e),
                    at=tip.tolist(),
                    no_overlay_mm=float(e + 4.5)
                    if w in ("outside", "robot") and kind == "side"
                    else None,
                )
            )
    for i in range(12):
        tip = pads[i][np.argmin(pads[i] @ Q[:, 2])]
        k = "Printed_corner" + ("" if i % 4 == 0 else f"_{i % 4:03}")
        d = min(
            trimesh.proximity.closest_point_naive(
                trimesh.Trimesh(g["vertices"], g["faces"], process=False), [tip / 1000]
            )[1][0]
            * 1000
            for g in STAND[k]
        )
        rows.append(
            dict(
                id=i + 1,
                part=k,
                kind="corner",
                unsigned_surface_distance_mm=float(d),
                signed_mm=float((tip - c) @ Q[:, 2] - TABLE["H"] * 1e3),
                at=tip.tolist(),
            )
        )
    val = []
    for r in csv.DictReader(
        open(LOCAL / "2026-12-09/new-chat-2/outputs/robotiq-2f140-opening-validation.csv")
    ):
        pre = int(r["pre"])
        g = 1000 * gap(last(fk(Q0, pre)))
        val.append(
            dict(
                pre=pre,
                quality=r["quality"],
                gap_mm=g,
                camera_mm=float(r["camera_gap_mm"]),
                error_mm=g - float(r["camera_gap_mm"]),
            )
        )
    report = dict(
        rows=rows,
        tip_nearest_mm=stats(tipdiff),
        support_vs_prior_mm=stats(control),
        gap=val,
        closed_mm=1000 * gap(last(fk(Q0, 255))),
        opening_error_mm=stats([r["error_mm"] for r in val if r["quality"] == "rgb_plane"]),
        no_overlay=stats([r["no_overlay_mm"] for r in rows if r.get("no_overlay_mm") is not None]),
        overlay=stats([r["signed_mm"] for r in rows if r.get("no_overlay_mm") is not None]),
        corner_surface=stats(
            [r["unsigned_surface_distance_mm"] for r in rows if r["kind"] == "corner"]
        ),
        **{
            k: stats([r["signed_mm"] for r in rows if r["kind"] == k])
            for k in ["floor", "corner", "side", "mid", "bottom"]
        },
    )
    print({k: v for k, v in report.items() if k not in ["rows", "gap"]})
    write(RESULT / "touch.json", report)


def probes(engine):
    targets = read(ART / "probes.json")
    specs = [
        dict(name=f"test{j}", kind="sphere", size=0.0009, mass=0.0004, pos=p["at"])
        for j, p in enumerate(targets)
    ]
    with Env(Config(engine=engine, hz=240, robot=False, objects=tuple(specs))) as e:
        e.reset()
        out = e.step()[4]
        for j, p in enumerate(targets):
            name = f"test{j}"
            matches = [c for c in out["contacts"] if name in (c["a"], c["b"])]
            p["partners"] = sorted(set(k for c in matches for k in (c["a"], c["b"]) if k != name))
            p["ok"] = p["key"] in p["partners"] if p["kind"] == "solid" else not p["partners"]
            p["delta_um"] = float(
                np.linalg.norm(out["objects"][name]["pose"][:3, 3] - p["at"] - [0, 0, -9.81 / 240**2])
                * 1e6
            )
        write(RESULT / f"probes-{engine}.json", targets)
        assert all(p["ok"] for p in targets)
        print(
            engine,
            "single tick",
            sum(x["ok"] for x in targets),
            "/",
            len(targets),
            [(p["key"], p["kind"], p["partners"]) for p in targets if not p["ok"]],
        )


if __name__ == "__main__":
    fk_report()
    for engine in sys.argv[1:] or ["mujoco", "isaac"]:
        probes(engine)
