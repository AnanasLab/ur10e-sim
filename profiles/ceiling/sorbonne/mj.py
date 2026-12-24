"""MuJoCo rigid dynamics. Robot replay uses prescribed link transforms."""

import xml.etree.ElementTree as ET
import time, os

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
from .model import *


def fmt(x):
    return " ".join("%.11g" % v for v in np.ravel(x))


def pose(T):
    q = xyzquat(T)
    return dict(pos=fmt(q[:3]), quat=fmt(np.roll(q[3:], 1)))


def compile_xml(cfg, items, links, visual=False, driven=False):
    root = ET.fromstring(
        '<mujoco model="Sorbonne"><compiler angle="radian" inertiafromgeom="auto"/><option gravity="0 0 -9.81" cone="elliptic" impratio="5" noslip_iterations="2" integrator="implicitfast" iterations="40" tolerance="1e-10"/><size memory="64M"/><asset/><worldbody/></mujoco>'
    )
    root.find("option").set("timestep", str(1 / cfg.physics_hz))
    asset = root.find("asset")
    world = root.find("worldbody")
    owners = {}
    bodies = {}
    made = set()
    # Hard non-pad contacts. Keep the restoring time near two solver samples
    # for fine time steps so that rapidly moving millimetre objects cannot
    # traverse a wall while the penalty is still building up.
    normal = fmt([2.04 / cfg.physics_hz, 2.0]) if cfg.physics_hz > 240 else ".0085 1"

    def geom(body, key, name, g, dynamic=False, mass=None):
        k = g.get("type", "mesh")
        attrs = dict(
            name=name,
            type=k,
            group="3",
            rgba="0.45 0.53 0.59 1",
            solref=normal,
            solimp=".99 .999 .0005",
            friction=".57 .0004 .0001",
            condim="4",
            **pose(shape_pose(g)),
        )
        if visual:
            attrs["rgba"] = ".45 .53 .59 0"
        if k == "mesh":
            m = "hull_" + g.get("mesh", name)
            if m not in made:
                ET.SubElement(
                    asset,
                    "mesh",
                    name=m,
                    vertex=fmt(g["vertices"]),
                    face=fmt(g["faces"]),
                    inertia="shell",
                )
                made.add(m)
            attrs["mesh"] = m
        else:
            attrs["size"] = fmt(np.asarray(g["size"]) / (2 if k == "box" else 1))
        if mass is not None:
            attrs["mass"] = str(mass)
        if key in RUBBER_PADS:
            attrs.update(
                friction="1.1 .003 .00015", priority="2", solref=".0095 2", solimp=".92 .97 .002"
            )
        if not dynamic:
            attrs.update(contype="2", conaffinity="1")
        ET.SubElement(body, "geom", **attrs)
        owners[name] = key

    for key, gs in STAND.items():
        for i, g in enumerate(gs):
            geom(world, key, f"{key}__{i}", g)
    if cfg.robot:
        for name, T in links.items():
            b = bodies[name] = ET.SubElement(world, "body", name=name, **pose(T))
            if driven:
                # The prescribed body is re-pinned exactly each substep. Explicit qvel is
                # critical: MuJoCo mocap updates have no contact-point velocity.
                b.set("gravcomp", "1")
                ET.SubElement(b, "freejoint", name="replay_" + name)
                ET.SubElement(b, "inertial", mass="1000", pos="0 0 0", diaginertia="100 100 100")
            else:
                b.set("mocap", "true")
        for name, g in robot_shapes():
            geom(bodies[name], name, "arm_" + g["name"], g)
    for k, s in items.items():
        # Integrate free bodies at COM; otherwise the explicit origin update
        # introduces a spurious O(dt) drift while the piece spins off-centre.
        com = mass_frame(s)[0] if driven and not s["fixed"] and s["kind"] == "piece" else None
        b = bodies[k] = ET.SubElement(
            world, "body", name=k, **pose(s["pose"] if com is None else s["pose"] @ mat(com))
        )
        if not s["fixed"]:
            ET.SubElement(b, "freejoint", name="free_" + k)
            if s["kind"] == "piece":
                spec = PIECES[s["symbol"].lower()]["inertia"]
                ET.SubElement(
                    b,
                    "inertial",
                    mass=str(s["mass"]),
                    pos=spec["pos"] if com is None else "0 0 0",
                    fullinertia=fmt(
                        np.fromstring(spec["fullinertia"], sep=" ") * s["mass"] / float(spec["mass"])
                    ),
                )
        for j, g in enumerate(shapes(s)):
            if com is not None:
                g = dict(g, p=shape_pose(g)[:3, 3] - com)
            geom(b, k, f"obj_{k}_{j}", g, not s["fixed"], s["mass"] if s["kind"] != "piece" else None)
    # Decouple tangential and normal reference times. A single short time
    # constant launches a sliding box into the air even on a plane.
    fixed = ["working_surface__0"]
    mobile = []
    for k, s in items.items():
        (fixed if s["fixed"] else mobile).extend(f"obj_{k}_{j}" for j, _ in enumerate(shapes(s)))
    if mobile:
        contact = ET.SubElement(root, "contact")
        for a, b in itertools.product(fixed, mobile):
            ET.SubElement(
                contact,
                "pair",
                geom1=a,
                geom2=b,
                condim="4",
                solref=normal,
                solreffriction=".04 1",
                solimp=".99 .999 .0005",
                friction=".57 .57 .0004 .0001 .0001",
            )
    if visual:
        from .native import visuals

        visuals(cfg, root, bodies, items, links)
    return ET.tostring(root, encoding="unicode"), owners


class Backend:
    def __init__(self, cfg):
        self.cfg = cfg
        self.key = None

    def reset(self, specs, links):
        self.items = specs
        # Poses for fixed bodies and shape definitions are model parameters.
        # Repeated resets of the same model do not need to format every stand vertex.
        # Initial poses remain in the identity. Random layouts rebuild a fresh model.
        signature = tuple(
            (
                k,
                s["kind"],
                str(s.get("symbol")),
                s.get("raised"),
                np.asarray(s["size"]).tobytes(),
                s["mass"],
                s["fixed"],
                s["pose"].tobytes(),
            )
            for k, s in specs.items()
        )
        if self.cfg.robot:
            signature += tuple((k, t.tobytes()) for k, t in links.items())
        if self.key != signature:
            xml, owners = compile_xml(self.cfg, specs, links, driven=True)
            import hashlib

            self.model_id = hashlib.sha256(xml.encode("utf-8")).hexdigest()
            self.m = mj.MjModel.from_xml_string(xml)
            self.d = mj.MjData(self.m)
            self.key = signature
            self.owner = [owners[self.m.geom(i).name] for i in range(self.m.ngeom)]
            self.names = list(links) if self.cfg.robot else []
            self.nlink = len(self.names)
            self.nq = self.nlink * 7
            self.nv = self.nlink * 6
            self.diff = np.empty(self.m.nv)
            for i, k in enumerate(self.names):
                assert self.m.joint("replay_" + k).qposadr[0] == i * 7
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        self.com = {}
        for k, s in specs.items():
            if not s["fixed"]:
                v = s["velocity"]
                u = v[:3]
                if s["kind"] == "piece":
                    self.com[k] = mass_frame(s)[0]
                    u = u + np.cross(v[3:], s["pose"][:3, :3] @ self.com[k])
                d.joint("free_" + k).qvel[:] = np.r_[u, s["pose"][:3, :3].T @ v[3:]]
        mj.mj_forward(m, d)
        return self.state()

    def advance(self, n, frames):
        m, d = self.m, self.d
        if not self.names:
            mj.mj_step(m, d, nstep=n)
        else:
            if frames is not None:
                t = np.stack([frames[k] for k in self.names], 1)
                q = np.roll(
                    R.from_matrix(t[:, :, :3, :3].reshape(-1, 3, 3)).as_quat().reshape(n, -1, 4),
                    1,
                    axis=2,
                )
                goals = np.concatenate([t[:, :, :3, 3], q], 2).reshape(n, self.nq)
                nxt = d.qpos.copy()
            else:
                fixed = d.qpos[: self.nq].copy()
            for i in range(n):
                if frames is None:
                    d.qvel[: self.nv] = 0.0
                else:
                    nxt[: self.nq] = goals[i]
                    mj.mj_differentiatePos(m, self.diff, m.opt.timestep, d.qpos, nxt)
                    d.qvel[: self.nv] = self.diff[: self.nv]
                mj.mj_step(m, d)
                d.qpos[: self.nq] = fixed if frames is None else goals[i]
                d.qacc_warmstart[: self.nv] = 0.0
            d.qvel[: self.nv] = 0.0 if frames is None else self.diff[: self.nv]
        mj.mj_forward(m, d)  # writes xpos, contacts for current q, not q(t-dt)
        return self.state()

    def state(self):
        m, d = self.m, self.d
        states = {}
        contacts = []
        for k, s in self.items.items():
            b = d.body(k)
            T = I.copy()
            T[:3, :3] = b.xmat.reshape(3, 3)
            T[:3, 3] = b.xpos
            vel = np.zeros(6)
            if not s["fixed"]:
                v = d.joint("free_" + k).qvel
                vel[:3] = v[:3]
                vel[3:] = T[:3, :3] @ v[3:]
                if k in self.com:
                    off = T[:3, :3] @ self.com[k]
                    T[:3, 3] -= off
                    vel[:3] -= np.cross(vel[3:], off)
            states[k] = dict(pose=T, velocity=vel)
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = map(int, c.geom)
            force = np.zeros(6)
            mj.mj_contactForce(m, d, i, force)
            contacts.append(
                dict(
                    a=self.owner[a],
                    b=self.owner[b],
                    pos=c.pos.copy(),
                    normal=c.frame[:3].copy(),
                    separation=float(c.dist),
                    normal_N=float(abs(force[0])),
                )
            )
        return dict(objects=states, contacts=contacts, solver_time=float(d.time))

    def checkpoint(self):
        """Numerical solver state, including warm starts and the simulation clock."""
        flag = mj.mjtState.mjSTATE_INTEGRATION
        data = np.empty(mj.mj_stateSize(self.m, flag), np.float64)
        mj.mj_getState(self.m, self.d, data, flag)
        return dict(model=self.model_id, version=mj.mj_versionString(), integration=data)

    def resume(self, cache, stamp):
        """Restore only the identical model and MuJoCo ABI. Caller can replay otherwise."""
        if cache.get("model") != self.model_id or cache.get("version") != mj.mj_versionString():
            return None
        a = cache.get("integration")
        flag = mj.mjtState.mjSTATE_INTEGRATION
        if (
            not isinstance(a, np.ndarray)
            or a.dtype != np.float64
            or a.shape != (mj.mj_stateSize(self.m, flag),)
            or not np.isfinite(a).all()
        ):
            return None
        mj.mj_setState(self.m, self.d, np.ascontiguousarray(a), flag)
        if abs(self.d.time - stamp) > 1e-6:
            return None
        # Positions and contact forces are derived data, outside of the state vector.
        mj.mj_forward(self.m, self.d)
        # Reject the shortcut if rebuilding the derived arrays changes the warm start.
        if not np.array_equal(self.checkpoint()["integration"], a):
            return None
        return self.state()

    def close(self):
        self.key = self.m = self.d = None
