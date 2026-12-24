"""Isolate whether sensor UVs, per-vertex shading, or the mesh accounts for room artifacts."""

from tools.surfaces import *
from sorbonne import native
from sorbonne.native import Native, make, mj, ET, meshfile
from sorbonne.visual import room_meshes

DST = DEST / "proxy"


def remove(ref):
    root = ET.fromstring(ref)
    for n in list(root.find("worldbody")):
        if (
            n.tag in ("light",)
            or n.get("name", "").startswith("active_panel")
            or n.get("name") == "mirror"
        ):
            root.find("worldbody").remove(n)
    for mat in root.find("asset").findall("material"):
        mat.set("specular", "0")
        mat.set("emission", "0")
        mat.set("rgba", "1 1 1 1")
    root.find("visual/headlight").attrib.update(
        dict(ambient="1 1 1", diffuse="0 0 0", specular="0 0 0")
    )
    return ET.tostring(root, encoding="unicode")


def run():
    builder = native.room_meshes
    cfg = Config(robot=False, quality="mj")
    est = Regions("mj", False)
    r = Native(cfg, "mj", False)
    refs = {}
    poses = {}
    results = {}
    for k in C:
        refs[k] = img(ART / "surround" / ("view_" + k + ".png")) if k != "wrist" else real(k)
        poses[k] = np.asarray(RIG[k].get("T_atlas", RIG[k]["T_reference"]))

    def single(mode, views, unlit=True):
        native.room_meshes = lambda: iter(views)
        xml = make(cfg, {}, meshes=[])
        r.load(remove(xml) if unlit else xml)
        x, o = r.capture({}, poses, {})
        row = {}
        for k, rgb in x.items():
            ref = refs[k]
            valid = np.all(rgb > 1, 2)
            v = np.where(valid)
            error = mae(rgb[v], ref[v]) if len(v[0]) else 999.0
            row[k] = [float(valid.mean()), float(error)]
            save = DST / (mode + "-" + k + ".png")
            put(save, rgb)
        print(mode, np.round([row[k] for k in C[1:]], 2).tolist(), flush=True)
        results[mode] = row

    try:
        vs = list(builder())
        print([(v["material"], len(v["data"])) for v in vs])
        for k in C[1:]:
            put(DST / ("gs-" + k + ".png"), refs[k])
        for item in vs:
            k = Path(item["tex"]).stem.replace("view_", "")
            if k not in C:
                continue
            single("only" + k, [item])
        single("all", vs)
        single("shaded", vs, False)
        for tag, i in [("flipy", 7), ("flipx", 6), ("normal", 0)]:
            data = []
            for v in vs:
                a = v["data"].copy()
                if i:
                    a[:, i] = 1.0 - a[:, i]
                else:
                    a[:, 3:6] = [0.0, 0.0, 1.0]
                data.append(dict(v, data=a))
            single(tag, data, tag != "normal")
        for k in C[1:]:
            names = ["gs", "only" + k, "all", "shaded", "flipy", "normal"]
            tiles = [img(DST / (j + "-" + k + ".png")) for j in names]
            montage(
                [v[:460, 780:1800] if k == "shoulder_down" else v for v in tiles],
                names,
                DST / (k + ".jpg"),
                2,
                250 if k == "shoulder_down" else 331,
                566 if k == "shoulder_down" else 442,
            )
        write(DST / "report.json", plain(results))
    finally:
        r.close()
        native.room_meshes = builder


if __name__ == "__main__":
    run()
