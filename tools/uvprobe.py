"""Calibrate the native reflective plane's UV convention without touching scene assets."""

from tools.plate import *
from sorbonne.native import *
from sorbonne.cycles import plain
from scipy.optimize import least_squares
from tools.grade import lens

D = RESULT / "fit" / "mj-uv"


def configure(source, filename, repeat, uniform):
    r = ET.fromstring(source)
    ET.SubElement(r.find("asset"), "texture", type="2d", file=str(filename), name="diagnostic")
    s = r.find("asset").find("material[@name='specular']")
    s.set("texture", "diagnostic")
    s.set("texuniform", uniform)
    s.set("texrepeat", fmt(repeat))
    return ET.tostring(r, encoding="unicode")


def run():
    D.mkdir(parents=True, exist_ok=True)
    name = "wrist"
    cfg = Config(robot=False, cameras=(name,), quality="mj")
    v = Native(cfg, "mj", False)
    links = last(fk(Q0, 0))
    cams = cameras(links)
    xml = make(cfg, {})
    uv = np.array([[0.25, 0.25], [0.5, 0.5], [0.69, 0.75], [0.40, 0.75], [0.80, 0.35], [0.19, 0.55]])
    sample = np.full((640, 1280, 3), 255, "u1")
    for j, w in enumerate(uv):
        cv.circle(sample, (w * [1280, 640]).astype(int), 8 + j * 4, (12, 12, 12), -1)
    put(D / "mask.png", sample)
    x, y = np.meshgrid(np.linspace(-0.61, 0.61, 1024), np.linspace(-0.256, 0.256, 424))
    p = np.stack([x, y, 0.00024 + x * 0], axis=2)
    xy = project(name, table_pose(), p).astype("f")

    def rgb():
        raw = v.capture(links, cams, {})[0][name]
        return cv.remap(lens(raw, name), xy, None, cv.INTER_LINEAR)

    v.load(xml)
    ref = rgb()
    report = {}
    for index, (repeat, uniform) in enumerate(
        [
            ([1.0, 1.0], "false"),
            ([1.0, 1.0], "true"),
            ([1 / 1.494, 1 / 0.738], "true"),
            ([2.0, 2.0], "false"),
        ]
    ):
        v.load(configure(xml, D / "mask.png", repeat, uniform))
        test = rgb()
        err = (ref.astype(float) - test).mean(2)
        n, L, st, c = cv.connectedComponentsWithStats(np.uint8(err > 22))
        obs = []
        for i in np.argsort(st[1:, -1]) + 1:
            if st[i, -1] < 8:
                continue
            u, w = np.int32(c[i])
            obs.append([x[w, u], y[w, u], st[i, -1]])
        print(index, "UV observed", np.round(obs[:12], 4))
        put(D / (str(index) + ".jpg"), test)
        report[str(index)] = dict(repeat=repeat, uniform=uniform, uv=uv, points=obs)
    v.close()
    write(D / "uv.json", plain(report))


if __name__ == "__main__":
    run()
