"""Camera projections and visual mesh assets shared by OpenGL implementations."""

from .model import *
import pickle


def projection(rig, near=None):
    f = float(rig.get("near", 0.012) if near is None else near)
    z = 60.0
    w, h = rig["size"]
    K = np.array(rig["K"])
    return np.array(
        [
            [2 * K[0, 0] / w, 0, 1 - 2 * (K[0, 2] + 0.5) / w, 0],
            [0, 2 * K[1, 1] / h, 2 * (K[1, 2] + 0.5) / h - 1, 0],
            [0, 0, -(z + f) / (z - f), -2 * z * f / (z - f)],
            [0, 0, -1, 0],
        ]
    )


def room_meshes():
    with (ART / "surround" / "proxy.pkl").open("rb") as f:
        meshes = pickle.load(f)
    for r in meshes:
        # Portable within the project tree.
        r["tex"] = str(ART / "surround" / Path(r["tex"]).name)
        yield r


def records(cfg, specs):
    with open(ART / "visual.pkl", "rb") as f:
        assets = pickle.load(f)
    present = set()
    standard = SCENE["pieces"]
    for r in assets:
        k = r["owner"]
        if k and (
            k in _robot_names
            and not cfg.robot
            or k not in _robot_names
            and (not cfg.chess or k not in specs)
        ):
            continue
        if k.startswith("piece_") or k == "clock" or "/Zinc_screw_head" in r["path"]:
            continue
        present.add(k)
        yield r
    from .fasteners import heads

    yield heads()
    if cfg.robot:
        from .harness import record

        yield record()
    if "clock" in specs:
        from .clock import records as dial

        yield from dial(specs["clock"]["raised"])
        present.add("clock")
    for name, s in specs.items():
        if s["kind"] != "piece":
            continue
        match = next("piece_" + sq for sq, p in standard.items() if p["symbol"] == s["symbol"])
        for r in assets:
            if r["owner"] == match:
                present.add(name)
                yield dict(r, owner=name, path="/Props/" + name)
    for name, s in specs.items():
        if name in present:
            continue
        import trimesh

        if s["kind"] == "sphere":
            m = trimesh.creation.icosphere(3, radius=s["size"])
        elif s["kind"] == "box":
            m = trimesh.creation.box(extents=s["size"])
        else:
            raise ValueError("No matching mesh for " + name)
        v = m.triangles.reshape(-1, 3)
        n = (
            m.vertex_normals[m.faces].reshape(-1, 3)
            if s["kind"] != "box"
            else np.repeat(m.face_normals, 3, axis=0)
        )
        data = np.column_stack([v, n, np.zeros((len(v), 2))]).astype("f")
        yield dict(
            data=data,
            path="/Props/" + name,
            owner=name,
            material="prop",
            diffuse=s.get("color", [0.6, 0.21, 0.03]),
            rough=0.35,
            metal=0.0,
            tex=None,
        )


_robot_names = set(last(fk(Q0, 0)))
