from tools.grade import *
from sorbonne import *
from sorbonne.native import *
from sorbonne.light import light
from scipy.spatial.transform import Rotation


def try_phase(v, specs, cfg):
    xml = ET.fromstring(make(cfg, specs))
    world = xml.find("worldbody")
    asset = xml.find("asset")
    Q = np.array(TABLE["Q"])
    T = mat(at_table(0.0, 0.0, 0.00024))
    T[:3, :3] = Q
    ET.SubElement(
        asset,
        "material",
        name="specular",
        rgba=".35 .4 .45 .115",
        reflectance=".28",
        specular=".07",
        shininess=".99",
    )
    ET.SubElement(
        world,
        "geom",
        name="mirror",
        type="plane",
        size=".749 .373 .04",
        material="specular",
        contype="0",
        conaffinity="0",
        group="1",
        mass="0",
        **pose(T),
    )
    ET.SubElement(asset, "material", name="panel", rgba="1 1 1 1", emission="1")
    for j, (x, y, z, dx, dy, p) in enumerate(light("raster")["lights"]):
        ET.SubElement(
            world,
            "geom",
            name="active_panel_" + str(j),
            type="box",
            size=fmt([dx / 2, dy / 2, 0.006]),
            material="panel",
            contype="0",
            conaffinity="0",
            group="1",
            mass="0",
            pos=fmt([x, y, z + 0.016]),
        )
    v.load(ET.tostring(xml, encoding="unicode"))
    m = v.m
    links = last(fk(Q0, 0))
    cams = cameras(links)
    target = F / "mirror2"
    target.mkdir(exist_ok=True)
    for i, (ref, alpha) in enumerate([(0.0, 0.0), (0.18, 1.0), (0.35, 1.0), (0.55, 1.0), (0.75, 1.0)]):
        m.mat_reflectance[m.material("specular").id] = ref
        m.mat_rgba[m.material("specular").id, 3] = alpha
        z, d = v.capture(links, cams, specs)
        for k, r in z.items():
            b, l, stats = grade(k, r, True)
            put(target / (k + "-" + str(i) + ".png"), b)
        print(i, v.scn.flags, d, flush=True)
    for k in C:
        ims = [real(k, ON), *[img(target / (k + "-" + str(i) + ".png")) for i in range(5)]]
        montage(
            ims,
            ["real", "no", "light", "medium", "large", "max"],
            target / (k + ".jpg"),
            3,
            219 if k in C[:2] else 292,
            390,
        )


if __name__ == "__main__":
    c = Config(engine="mujoco", chess=True, quality="mj", led=True)
    specs = objects(c, {})
    v = Native(c, c.quality, True)
    try:
        try_phase(v, specs, c)
    finally:
        v.close()
