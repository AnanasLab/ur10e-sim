"""Generate native launchable assets. All paths within each scene directory are relative."""

from sorbonne import *
from sorbonne.model import *
import numpy as np, sys, hashlib, shutil, os
from pathlib import Path
from sorbonne.cycles import plain

OUT = ROOT / "scenes"
SETS = dict(
    empty=dict(robot=False),
    stand=dict(),
    drop=dict(
        objects=(block(xyz=at_table(0.21, -0.055, 0.18)), sphere(xyz=at_table(-0.12, 0.10, 0.15)))
    ),
    chess=dict(chess=True),
    chess_led=dict(chess=True, led=True),
)


def asset(src, dst):
    if dst.exists() and src.stat().st_size == dst.stat().st_size and sha(dst) == sha(src):
        return
    dst.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src, dst)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def mjcf(cfg, name):
    from sorbonne.mj import compile_xml, mj, ET

    d = OUT / "mujoco"
    d.mkdir(parents=True, exist_ok=True)
    items = objects(cfg, {})
    links = last(fk(Q0, 0))
    xml, owners = compile_xml(cfg, items, links, visual=True)
    tree = ET.fromstring(xml)
    # MuJoCo stores a single near distance relative to extent. Keep the optical
    # axes clear of all housings in an unmodified native XML viewer.
    tree.find("visual/map").set("znear", str((max(v["near"] for v in RIG.values()) + 0.001) / 1.5))
    from sorbonne.plate import pixels, TEX
    from sorbonne.mjlight import parameters

    tex = tree.find("asset/texture[@name='" + TEX + "']")
    if tex is not None:
        import cv2 as cv

        plate = pixels(items, parameters()["plateTone"])
        fname = ART / ("deck-" + hashlib.sha256(plate.tobytes()).hexdigest()[:16] + ".png")
        assert cv.imwrite(str(fname), plate)
        tex.attrib.clear()
        tex.attrib.update(name=TEX, type="2d", file=str(fname))
    for x in tree.iter():
        if "file" in x.attrib:
            src = Path(x.get("file")).resolve()
            dest = Path("meshes" if src.suffix == ".msh" else "textures") / src.name
            asset(src, d / dest)
            x.set("file", dest.as_posix())
    ET.indent(tree, space="  ")
    p = d / (name + ".xml")
    p.write_text(ET.tostring(tree, encoding="unicode") + "\n")
    assert str(ROOT) not in p.read_text()
    m = mj.MjModel.from_xml_path(str(p))
    data = mj.MjData(m)
    mj.mj_forward(m, data)
    result = dict(
        bodies=m.nbody,
        cams=m.ncam,
        geoms=m.ngeom,
        meshes=m.nmesh,
        colliders=int((m.geom_contype != 0).sum()),
        robots=m.nmocap,
        contacts=int(data.ncon),
    )
    assert m.ncam == 4 and result["colliders"] == len(owners)
    opt = mj.MjvOption()
    cam = mj.MjvCamera()
    scene = mj.MjvScene(m, maxgeom=2000)
    calibrations = {}
    for k, t in cameras(links).items():
        id = m.camera(k).id
        c = data.camera(k)
        assert (
            np.max(abs(t[:3, 3] - c.xpos)) < 2e-6
            and np.max(abs(t[:3, :3] - c.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]))) < 2e-6
        )
        cam.type = mj.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = id
        mj.mjv_updateScene(m, data, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
        f = scene.camera[0]
        r = RIG[k]
        w, h = r["size"]
        K = np.array(r["K"])
        n = f.frustum_near
        calibrations[k] = dict(
            near=n,
            top=f.frustum_top,
            bot=f.frustum_bottom,
            center=f.frustum_center,
            width=f.frustum_width,
            expected=[
                (K[1, 2] + 0.5) * n / K[1, 1],
                (K[1, 2] + 0.5 - h) * n / K[1, 1],
                (w / 2 - 0.5 - K[0, 2]) * n / K[0, 0],
                0.5 * w * n / K[0, 0],
            ],
        )
    for i in range(240):
        mj.mj_step(m, data)
    mj.mj_forward(m, data)
    result.update(cameras=calibrations, time=data.time, contacts_final=data.ncon)
    assert np.isfinite(data.qpos).all() and abs(1 - data.time) < 1e-10
    if cfg.chess or cfg.objects:
        assert data.ncon > 0
    print(name, result["geoms"], result["colliders"], result["contacts_final"])
    return plain(result)


def physics():
    # Build exactly the same private CPU PhysicsStage used by Env before merging visuals.
    d = ART / "native"
    d.mkdir(parents=True, exist_ok=True)
    for name, args in SETS.items():
        cfg = Config(engine="isaac", **args)
        if name == "chess_led":
            asset(d / "chess.usdc", d / "chess_led.usdc")
            continue
        with Env(cfg) as e:
            o, i = e.reset()
            assert e.client.call("export", "native/" + name)
        print(name, "physics", len(i["objects"]), d)


def bundle():
    entries = {}
    for base in (OUT / "isaac", OUT / "mujoco"):
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            entries[p.relative_to(OUT).as_posix()] = dict(bytes=p.stat().st_size, sha256=sha(p))
    write(OUT / "manifest.json", entries)


if __name__ == "__main__":
    dest = RESULT / "exports"
    dest.mkdir(parents=True, exist_ok=True)
    action = sys.argv[1]
    if action == "physics":
        physics()
    elif action == "bundle":
        bundle()
    else:
        if action == "mujoco":
            build = mjcf
        elif action == "isaac":
            from tools.usd_scene import usd as build
        else:
            raise ValueError(action)
        records = {}
        for name in sys.argv[2:] or SETS:
            records[name] = build(Config(engine=action, **SETS[name]), name)
            write(dest / (action + "-build.json"), records)
