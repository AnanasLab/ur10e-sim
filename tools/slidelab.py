"""Solver controls for spurious lift on horizontal sliding. No policy and no external forces."""

from sorbonne import *
from sorbonne.model import *
from sorbonne.cycles import plain
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader


def archived_xml():
    # Keep the original free-sliding XML without the new explicit pairs.
    name = "sorbonne.slider_reference"
    loader = SourceFileLoader(name, str(ROOT / "tools/controls/mj.before"))
    archive = module_from_spec(spec_from_loader(name, loader))
    loader.exec_module(archive)
    return archive.compile_xml


from sorbonne.mj import mj

compile_xml = archived_xml()
import xml.etree.ElementTree as ET
import time, sys

D = RESULT / "sliding"


def simulation(c, opt, v=0.68, level=0.0, hz=240, z=0.00005, duration=0.5):
    """Use a fresh native MuJoCo model with a single selected XML difference."""
    t = table_pose(0.2, 0, level + 0.010 + z)
    vel = t[:3, 0] * v
    spec = [block("slider", pose=t, size=[0.062, 0.048, 0.020], velocity=[*vel, 0, 0, 0])]
    if level:
        spec.append(
            block("reference", pose=table_pose(z=level - 0.0035), fixed=True, size=(1.19, 0.47, 0.007))
        )
    xml, _ = compile_xml(c, objects(c, {"objects": spec}), {}, driven=True)
    root = ET.fromstring(xml)
    settings = opt.copy()
    controls = settings.pop("pair", None)
    if controls:
        surf = "obj_reference_0" if level else "working_surface__0"
        common = dict(
            geom1=surf,
            geom2="obj_slider_0",
            condim="4",
            friction=".57 .57 .0004 .0001 .0001",
            solref=".0085 1",
            solimp=".99 .999 .0005",
        )
        pair = ET.SubElement(ET.SubElement(root, "contact"), "pair", **dict(common, **controls))
    for item in root.iter("geom"):
        if "normal" in settings:
            item.set("solref", settings["normal"])
        if "imp" in settings:
            item.set("solimp", settings["imp"])
        if "friction" in settings:
            item.set("friction", settings["friction"])
        if "dim" in settings:
            item.set("condim", str(settings["dim"]))
    for k, j in settings.items():
        if k not in ("normal", "imp", "friction", "dim"):
            root.find("option").set(k, str(j))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.opt.timestep = 1.0 / hz
    d = mj.MjData(m)
    d.joint("free_slider").qvel[:3] = vel
    a = d.body("slider")
    trace = []
    first = None
    for j in range(round(hz * duration)):
        mj.mj_step(m, d)
        if first is None and d.ncon:
            ct = d.contact[0]
            first = dict(
                step=j + 1,
                normal=t[:3, :3].T @ ct.frame[:3],
                contacts=d.ncon,
                ref=ct.solref.copy(),
                reffriction=ct.solreffriction.copy(),
            )
        Rb = R.from_quat(np.roll(d.qpos[3:7], -1)).as_matrix()
        h = (d.qpos[:3] - t[:3, 3]) @ t[:3, 2] + z
        lift = h + 0.010 - abs(t[:3, 2] @ Rb) @ np.array([0.031, 0.024, 0.01])
        dv = t[:3, :3].T @ d.qvel[:3]
        trace.append([*((d.qpos[:3] - t[:3, 3]) @ t[:3, :3]), *dv, lift, d.ncon])
    mtx = np.array(trace)
    # Continuous straight reference with friction opposing slip and the component of gravity along X.
    tms = (np.arange(len(trace)) + 1) / hz
    decel = 9.81 * (0.57 * t[2, 2] + np.sign(v) * t[2, 0])
    tau = np.minimum(tms, abs(v) / decel)
    desired = v * tau - 0.5 * np.sign(v) * decel * tau**2
    measured = mtx[:, 0]
    return plain(
        dict(
            timing=hz,
            level=level,
            v=v,
            z=z,
            first=first,
            expected_mm=1000 * desired[-1],
            dx_mm=1000 * measured[-1],
            peak_height_mm=1000 * max(mtx[1:, 2] + z),
            max_lift_mm=1000 * max(mtx[1:, 6]),
            max_pen_mm=-1000 * min(mtx[:, 6]),
            error_mm=1000 * (measured[-1] - desired[-1]),
            trajectory_rmse_mm=1000 * np.sqrt(np.mean((measured - desired) ** 2 + mtx[:, 2] ** 2)),
            initial_velocity=mtx[:8, 3:6].tolist(),
            final_v=mtx[-1, 3:6].tolist(),
            contact_frac=np.mean(mtx[:, 7] > 0),
        )
    )


def choices():
    yield "original", {}
    yield "noslip", dict(noslip_iterations=2)
    yield "pyramid", dict(cone="pyramidal")
    yield "pyramid+noslip", dict(cone="pyramidal", noslip_iterations=2)
    yield "slip", dict(dim=1)
    yield "friction=.05", dict(friction=".05 .0004 .0001")
    yield "condim3", dict(dim=3)
    for i in (0.009, 0.014, 0.025, 0.048, 0.090, 0.15, 0.235, 0.40, 1.0):
        yield "tc" + str(i), dict(normal=f"{i} 1")
        yield "ft" + str(i), dict(pair=dict(solreffriction=f"{i} 1"))
        yield "ns" + str(i), dict(noslip_iterations=3, pair=dict(solreffriction=f"{i} 1"))
    for i in (0.1, 0.3, 0.55, 0.75, 0.9, 0.95, 0.99, 0.999, 0.9999):
        yield "imp" + str(i), dict(imp=f"{i} {i} .001")
        yield "ins" + str(i), dict(noslip_iterations=3, imp=f"{i} {i} .001")


def controls():
    opt = list(choices())
    cfg = Config(robot=False)
    D.mkdir(parents=True, exist_ok=True)
    for level in (0.0, 0.120):
        trials = []
        for name, c in opt:
            r = simulation(cfg, c, level=level)
            trials.append(dict(name=name, opt=c, **r))
            print(
                name,
                *np.round(
                    [
                        r[k]
                        for k in (
                            "max_lift_mm",
                            "max_pen_mm",
                            "error_mm",
                            "trajectory_rmse_mm",
                            "contact_frac",
                        )
                    ],
                    4,
                ),
                flush=True,
            )
        for hz in (360, 480, 720, 960, 1920):
            trials.append(dict(name=f"tick{hz}", opt={}, **simulation(cfg, {}, level=level, hz=hz)))
        write(D / ("table.json" if level == 0 else "plinth.json"), trials)


if __name__ == "__main__":
    controls()
