"""Source geometry in metres, UR Base, +Z up. Poses are column transforms."""

from dataclasses import dataclass, field, asdict
from copy import deepcopy
import re, itertools
import numpy as np
from scipy.spatial.transform import Rotation as R
from .paths import *

SCENE = read(ART / "scene.json")
ARM = read(ART / "robot.json")
RIG = read(ART / "rig.json")["cameras"]
RIG["wrist"]["near"] = 0.025
# The source pose is retained. The final optical extrinsics are a separate calibration asset.
if (ART / "extrinsics.json").exists():
    for k, T in read(ART / "extrinsics.json").items():
        RIG[k]["T_atlas"] = RIG[k]["T_reference"]
        RIG[k]["T_reference"] = T
TABLE = read(ART / "table.json")
STAND = read(ART / "stand.json")
PIECES = read(ART / "pieces.json")
Q0 = np.array(SCENE["q"])
PLATES = frozenset(("working_surface", "guard_near", "guard_far"))
RUBBER_PADS = frozenset(("left_inner_finger_pad", "right_inner_finger_pad"))
CAMERAS = ("wrist", "shoulder_down", "left", "right")
JOINTS = tuple(b["joint"] for b in ARM["bodies"] if "index" in b)
I = np.eye(4)


def mat(p=(0, 0, 0), q=(0, 0, 0, 1)):
    x = I.copy()
    x[:3, :3] = R.from_quat(q).as_matrix()
    x[:3, 3] = p
    return x


def xyzquat(x):
    return np.r_[x[:3, 3], R.from_matrix(x[:3, :3]).as_quat()]


def asmat(x):
    x = np.array(x, float)
    if x.shape == (7,):
        x = mat(x[:3], x[3:])
    if (
        x.shape != (4, 4)
        or not np.isfinite(x).all()
        or not np.allclose(x[3], [0, 0, 0, 1])
        or not np.allclose(x[:3, :3].T @ x[:3, :3], np.eye(3), atol=1e-5)
        or np.linalg.det(x[:3, :3]) < 0
    ):
        raise ValueError("Expected rigid 4x4 or xyz + xyzw")
    return x


def angle(pre):
    return float(np.interp(pre, np.arange(256), ARM["pre_angles"]))


def check_seed(seed):
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return int(seed)


def check(q, pre):
    q = np.asarray(q, float)
    if q.shape != (6,) or not np.isfinite(q).all() or (abs(q) > 2 * np.pi).any():
        raise ValueError("Six radians within ±2π")
    if (
        isinstance(pre, (bool, np.bool_))
        or not isinstance(pre, (int, float, np.integer, np.floating))
        or not 0 <= pre <= 255
    ):
        raise ValueError("PRE out of range")
    return q, float(pre)


LINKS = [
    (
        b["name"],
        b["parent"],
        mat(b["p"], b["q"]),
        b.get("index"),
        b.get("ratio"),
        np.array(b.get("axis", [0, 0, 0])),
    )
    for b in ARM["bodies"]
]


def fk(q, pre):
    # A batch dimension for a full control interval includes every collision sample.
    q = np.atleast_2d(q)
    a = np.interp(np.broadcast_to(pre, len(q)), np.arange(256), ARM["pre_angles"])
    poses = {None: np.broadcast_to(I, (len(q), 4, 4))}
    for name, parent, frame, idx, ratio, axis in LINKS:
        m = poses[parent] @ frame
        if idx is not None or ratio is not None:
            v = q[:, idx] if idx is not None else a * ratio
            m[:, :3, :3] = m[:, :3, :3] @ R.from_rotvec(v[:, None] * axis).as_matrix()
        poses[name] = m
    del poses[None]
    return poses


def last(f):
    return {k: v[-1] for k, v in f.items()}


def gap(f):
    return max(
        0.0,
        float(
            np.linalg.norm(f["left_inner_finger_pad"][:3, 3] - f["right_inner_finger_pad"][:3, 3])
            - 0.0075
        ),
    )


_ref = last(fk(Q0, 0))
for k, v in RIG.items():
    c = v["parent"]
    v["T_parent_optical"] = (np.linalg.inv(_ref.get(c, I)) @ np.asarray(v["T_reference"])).tolist()


def cameras(links, offsets=None):
    return {
        k: links.get(r["parent"], I) @ np.array(r["T_parent_optical"]) @ (offsets or {}).get(k, I)
        for k, r in RIG.items()
    }


def table_pose(x=0.0, y=0.0, z=0.0):
    """Pose parallel to the measured working surface. x,y,z are table-local metres."""
    T = I.copy()
    T[:3, :3] = np.asarray(TABLE["Q"])
    T[:3, 3] = at_table(x, y, z)
    return T


def at_table(x=0.0, y=0.0, z=0.0):
    return np.array(TABLE["center"]) + np.array(TABLE["Q"]) @ np.array([x, y, z])


def block(name="block", xyz=None, **overrides):
    """Object spec. size gives full lengths in metres, pose origin is the centre."""
    spec = dict(
        name=name,
        kind="box",
        size=[0.04] * 3,
        mass=0.065,
        pos=list(xyz if xyz is not None else at_table(0.18, 0, 0.2)),
        color=[0.86, 0.19, 0.04],
    )
    if "pose" in overrides and xyz is None:
        spec.pop("pos")
    return dict(spec, **overrides)


def sphere(name="ball", xyz=None, radius=0.02, **overrides):
    """Object spec. radius is in metres. Initial velocity is world [vx,vy,vz,wx,wy,wz]."""
    return block(name, xyz, **dict(dict(kind="sphere", size=radius, mass=0.03), **overrides))


def objects(cfg, opts):
    items = []
    if cfg.chess:
        B, C = map(asmat, (opts.get("board", SCENE["board"]), opts.get("clock", SCENE["clock"])))
        pressed = opts.get("clock_pressed", "right")
        if pressed not in ("left", "right"):
            raise ValueError("clock_pressed must be left or right, facing the displays")
        items.extend(
            [
                dict(
                    name="board",
                    kind="box",
                    size=[0.4325, 0.42, 0.03],
                    pose=(B @ mat([0, 0, -0.015])).tolist(),
                    fixed=True,
                    builtin=True,
                ),
                dict(
                    name="clock",
                    kind="box",
                    size=[0.140, 0.093, 0.052],
                    pose=(C @ mat([0, 0, 0.020])).tolist(),
                    fixed=True,
                    builtin=True,
                ),
            ]
        )
        for sq, p in opts.get("pieces", SCENE["pieces"]).items():
            if (
                not isinstance(p, dict)
                or not isinstance(sq, str)
                or not re.fullmatch("[a-h][1-8]", sq)
                or not {"x", "y", "symbol"} <= p.keys()
            ):
                raise ValueError("Expected algebraic square labels and pose records")
            if not isinstance(p["symbol"], str) or p["symbol"].lower() not in PIECES:
                raise ValueError("Bad piece symbol")
            T = B @ mat([p["x"], p["y"], 0.00005], R.from_euler("z", p.get("yaw", 0.0)).as_quat())
            items.append(
                dict(
                    name="piece_" + sq,
                    kind="piece",
                    symbol=p["symbol"],
                    pose=T.tolist(),
                    mass=float(PIECES[p["symbol"].lower()]["inertia"]["mass"]),
                )
            )
    elif {"board", "clock", "pieces", "clock_pressed"} & set(opts):
        raise ValueError("Board options require chess=True")
    extra = list(opts.get("objects", cfg.objects))
    for obj in extra:
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            raise ValueError("Every object must be a mapping with a name")
        if type(obj.get("fixed", False)) is not bool:
            raise ValueError("fixed must be boolean")
        if (
            "builtin" in obj
            or obj.get("name") in ("board", "clock", "world")
            or obj.get("name", "").startswith("piece_")
        ):
            raise ValueError("Reserved object name")
    items += extra
    out = {}
    for spec in items:
        s = dict(spec)
        k = s["name"]
        if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", k) or k in out or k in STAND or k in _ref:
            raise ValueError(f"Bad or duplicate object: {k}")
        kind = s.get("kind", "box")
        if kind not in ["box", "sphere", "piece"]:
            raise ValueError("Use box, sphere or piece")
        if kind == "piece" and (
            not isinstance(s.get("symbol"), str) or s["symbol"].lower() not in PIECES
        ):
            raise ValueError("Bad piece")
        if kind == "piece":
            if "color" in s or "size" in s:
                raise ValueError("The symbol of a chess piece determines size and colour")
            s.setdefault("mass", float(PIECES[s["symbol"].lower()]["inertia"]["mass"]))
        elif "symbol" in s:
            raise ValueError("A symbol requires kind=piece")
        if "color" in s:
            color = np.asarray(s["color"], float)
            if (
                color.shape != (3,)
                or not np.isfinite(color).all()
                or color.min() < 0
                or color.max() > 1
            ):
                raise ValueError("color must contain three linear channels in [0,1]")
            s["color"] = color.tolist()
        if "pose" in s and ("pos" in s or "quat" in s):
            raise ValueError("Specify either pose or pos plus quat")
        if set(s) - {
            "kind",
            "name",
            "pose",
            "pos",
            "quat",
            "color",
            "size",
            "mass",
            "velocity",
            "fixed",
            "symbol",
            "builtin",
        }:
            raise ValueError("Unknown object field")
        size = np.asarray(s.get("size", [0.04] * 3 if kind == "box" else 0.02), float)
        if (
            not np.isfinite(size).all()
            or np.any(size <= 0)
            or size.shape != ((3,) if kind == "box" else ())
        ):
            raise ValueError("Box: full xyz lengths. Sphere: radius")
        T = (
            asmat(s["pose"])
            if "pose" in s
            else asmat(np.r_[s.get("pos", at_table(0.1, 0, 0.2)), s.get("quat", [0, 0, 0, 1])])
        )
        if s.get("fixed", False) and np.any(s.get("velocity", [0.0] * 6)):
            raise ValueError("A fixed object cannot have initial velocity")
        v = np.asarray(s.get("velocity", [0.0] * 6), float)
        m = float(s.get("mass", 0.05))
        if (
            v.shape != (6,)
            or not np.isfinite(v).all()
            or not np.isfinite(T).all()
            or not m > 0
            or not np.isfinite(m)
        ):
            raise ValueError("Invalid start state")
        out[k] = dict(
            s,
            kind=kind,
            mass=m,
            size=size.tolist(),
            pose=T,
            velocity=v,
            fixed=bool(s.get("fixed", False)),
        )
    if cfg.chess:
        out["clock"]["raised"] = "left" if pressed == "right" else "right"
    return out


def mass_frame(s):
    """COM in the prop frame and principal moments/axes. COM of a piece is above its base."""
    if s["kind"] != "piece":
        return np.zeros(3), None, None
    p = PIECES[s["symbol"].lower()]["inertia"]
    xx, yy, zz, xy, xz, yz = np.fromstring(p["fullinertia"], sep=" ") * s["mass"] / float(p["mass"])
    val, M = np.linalg.eigh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    if np.linalg.det(M) < 0:
        M[:, 0] *= -1
    assert min(val) > 0
    return np.fromstring(p["pos"], sep=" "), val, M


def shapes(s):
    if s["name"] == "clock" and s["kind"] == "box":
        from .clock import collisions

        yield from collisions()[s["raised"]]
    elif s["kind"] == "piece":
        yield from PIECES[s["symbol"].lower()]["collision"]
    else:
        yield dict(type=s["kind"], size=s["size"])


def shape_pose(g):
    return mat(g.get("p", g.get("pos", [0, 0, 0])), g.get("q", [0, 0, 0, 1]))


def robot_shapes():
    for g in ARM["attachments"]:
        yield g["body"], dict(g, type="mesh" if "vertices" in g else "box")


RASTER_MODES = ("draft", "fast", "soft", "room", "sh3", "studio")
CUDA_MODES = ("rtx-cuda", "rtx-sync", "rtx-speed")
LOW_LATENCY = ("rtx-live", "rtx-now") + CUDA_MODES
RAY_MODES = CUDA_MODES + (
    "rtx",
    "rtx-live",
    "rtx-now",
    "rtx-low",
    "rtx-room",
    "rtx-single",
    "rtx-still",
)
NATIVE_MODES = ("mj", "mj-low")
CYCLES_MODES = ("cycles", "cycles-preview")


def qualities(engine="mujoco"):
    """Valid render choices for this solver, including physics alone."""
    if engine not in ("isaac", "mujoco"):
        raise ValueError("engine")
    return (
        ("off",)
        + RASTER_MODES
        + RAY_MODES
        + CYCLES_MODES
        + (NATIVE_MODES if engine == "mujoco" else ())
    )


def validate_mode(mode, engine):
    allowed = qualities(engine)
    if mode not in allowed:
        raise ValueError(f"Unsupported quality {mode!r} for {engine}. Choose from {allowed}")


@dataclass(frozen=True)
class Config:
    """Immutable selection of solver, scene contents and sampling.

    physics_hz must be divisible by hz. Poses are UR Base transforms in metres.
    See docs/api.md for the observation schema, options and renderer families.
    """

    engine: str = "mujoco"
    robot: bool = True
    chess: bool = False
    objects: tuple = ()
    cameras: tuple = CAMERAS
    seed: int = 0
    physics_hz: int = 240
    hz: int = 15
    quality: str = "off"
    led: bool = False
    background: str = "hybrid"
    camera_profile: bool = True
    appearance_seed: int | None = None

    def __post_init__(self):
        if self.engine not in ("mujoco", "isaac"):
            raise ValueError("engine")
        if (
            not all(type(v) is int and v > 0 for v in (self.physics_hz, self.hz))
            or self.physics_hz % self.hz
        ):
            raise ValueError("hz must divide physics_hz")
        validate_mode(self.quality, self.engine)
        if self.background not in ("live","bare","mesh","hybrid"):
            raise ValueError("background must be live, bare, mesh or hybrid")
        if type(self.camera_profile) is not bool:
            raise ValueError("camera_profile must be boolean")
        if self.appearance_seed is not None:
            object.__setattr__(self,"appearance_seed",check_seed(self.appearance_seed))
        object.__setattr__(self, "seed", check_seed(self.seed))
        if any(type(v) is not bool for v in (self.led, self.robot, self.chess)):
            raise ValueError("robot, chess and led must be boolean")
        object.__setattr__(
            self, "cameras", (self.cameras,) if isinstance(self.cameras, str) else tuple(self.cameras)
        )
        object.__setattr__(self, "objects", tuple(deepcopy(self.objects)))
        if len(set(self.cameras)) != len(self.cameras) or not set(self.cameras) <= set(CAMERAS):
            raise ValueError("camera names")

    def save(self, path):
        """Write a portable JSON configuration, including initial prop specifications."""

        def values(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, np.generic):
                return v.item()
            if isinstance(v, dict):
                return {k: values(a) for k, a in v.items()}
            if isinstance(v, (list, tuple)):
                return [values(a) for a in v]
            return v

        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        write(path, values(asdict(self)))

    @classmethod
    def load(cls, path, **kw):
        """Read a JSON configuration. Explicit keyword arguments override saved fields."""
        return cls(**dict(read(path), **kw))

