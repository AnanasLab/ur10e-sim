"""Write the small, offline touch explorer using the actual collision sections and calibrated FK."""

from tools.touch_rebuild import *
from tools.plate import real
import shapely as sh, base64, cv2 as cv

SRC_HTML = ROOT / "viewer/touch.html"
Q = np.array(TABLE["Q"])
center = 1000 * np.array(TABLE["center"])


def mm(x):
    return (x * 1000 - center) @ Q


def solids():
    for k, parts in STAND.items():
        name = (
            "table"
            if k == "working_surface"
            else "clear"
            if k.startswith("Clear_span")
            else "wall"
            if k.startswith("guard_")
            else "corner"
            if k.startswith("Printed_")
            else "metal"
        )
        for p in parts:
            v = mm(np.array(p["vertices"]))
            f = np.array(p["faces"])
            yield k, name, v, f


def cuts(r, parts, links):
    X = np.array(r["local_mm"])
    tip = np.array(r["at"])
    if r["kind"] == "floor":
        u = np.array([1.0, 0.0, 0.0])
    elif r["kind"] == "corner":
        u = unit(np.array([*np.sign(X[:2]), 0]))
    else:
        u = np.array(AX[r["part"]], float)
    z = np.array([0.0, 0.0, 1.0])
    b = np.c_[u, z, np.cross(u, z)]
    cuts = defaultdict(list)
    for k, name, v, f in parts:
        local = (v - X) @ b
        if (
            local[:, 2].max() < 0.0
            or local[:, 2].min() > 0.0
            or (local[:, :2].max(0) < -80).any()
            or (local[:, :2].min(0) > 80).any()
        ):
            continue
        dist = local[:, 2]
        a, bx = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]])).T
        keep = (dist[a] >= 0) != (dist[bx] >= 0)
        if not keep.any():
            continue
        A, B = local[a[keep]], local[bx[keep]]
        pts = A[:, :2] + (B - A)[:, :2] * (A[:, 2] / (A[:, 2] - B[:, 2]))[:, None]
        shape = sh.intersection(sh.convex_hull(sh.multipoints(pts)), sh.box(-88, -88, 88, 88))
        if shape.area > 0.00001:
            cuts[name].append(shape)
    panels = []
    for key, polygons in cuts.items():
        for poly in sh.get_parts(sh.union_all(polygons, grid_size=0.003)):
            if poly.area > 0:
                panels.append([key, np.array(poly.exterior.coords).round(3)])
    fingers = []
    for k, g in robot_shapes():
        if k not in RUBBER_PADS:
            continue
        L = links[k] @ shape_pose(g)
        V = np.array(list(itertools.product([-1, 1], repeat=3))) * g["size"] / 2.0
        w = V @ L[:3, :3].T + L[:3, 3]
        pos = (mm(w) - X) @ b
        fingers.append(np.array(sh.convex_hull(sh.multipoints(pos[:, :2])).exterior.coords).round(2))
    return dict(panels=panels, pads=fingers)


def photo(k):
    photo = real(k)
    W, H = photo.shape[1], photo.shape[0]
    if W > 1040:
        photo = cv.resize(photo, (1040, round(H * 1040 / W)), interpolation=cv.INTER_AREA)
    return dict(
        size=[W, H],
        jpg="data:image/jpeg;base64,"
        + base64.b64encode(cv.imencode(".jpg", photo[:, :, ::-1], [1, 90])[1]).decode("ascii"),
    )


def execute_assets():
    info = read(RESULT / "touch-rebuild.json")
    audit = read(RESULT / "stand-audit.json")
    parts = list(solids())
    m = {
        "q": Q,
        "origin": center,
        "photos": {k: photo(k) for k in CAMERAS},
        "dimensions": audit["clear_xy_by_height_mm"],
        "measure": info["interior"],
        "modelHeight": 1000 * TABLE["H"],
        "frame": info["fk"],
        "rows": [],
    }
    frame = info["fk"]
    for h in [0, 1]:
        name = "at_upper_inner_mm" if h else "at_floor_mm"
        c = info["walls"]
        X = [-c["guard_near"][name], c["guard_far"][name]]
        Y = [-c["Clear_span_outside"][name], c["Clear_span_robot"][name]]
        p = np.array([[X[x], Y[y], h * frame["height"]] for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]])
        m["lowerFK" if not h else "upperFK"] = (
            (p @ np.array(frame["Q"]).T + frame["base"] - center) @ Q
        ).round(3)
    m["solids"] = [[k, v.round(2)] for _, k, v, f in parts]
    for r in sorted(info["touches"], key=lambda t: (t["id"], t["kind"] == "bottom")):
        i = r["id"] - 1
        links = last(fk(qs[i], 255))
        item = cuts(r, parts, links)
        m["rows"].append(dict(r, cut=item))
    m["gap"] = read(RESULT / "touch.json")["gap"]
    print(
        "solids",
        len(parts),
        "rows",
        len(m["rows"]),
        "cuts",
        sum(bool(r["cut"]["panels"]) for r in m["rows"]),
    )
    if SRC_HTML.exists():
        target = RESULT / "report"
        target.mkdir(parents=True, exist_ok=True)
        data = json.dumps(plain(m), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        (target / "contacts.html").write_text(SRC_HTML.read_text().replace("/* DATA */null", data))
    else:
        write(RESULT / "contact-data.json", plain(m))


if __name__ == "__main__":
    execute_assets()
