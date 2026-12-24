"""Source-timed 8x4 shoulder diagnostic, separate optics and poses. No Euler fitting."""

from tools.plate import *
import csv, sys, hashlib, time
from sorbonne.visual import records
from sorbonne.light import light
from scipy.spatial.transform import Rotation

K = "shoulder_down"
data = read(ATLAS / "work/chess_hd/timeline.json")
rows = data["rows"]
poses = list(csv.DictReader(open(ATLAS / "outputs/SceneAtlas/poses.csv", encoding="utf-8-sig")))
delta = np.array(read(ATLAS / "work/rounded/model.json")["delta"][K])
D = RESULT / "folded"
D.mkdir(exist_ok=True)
board = data["board"]
B = I.copy()
B[:3, :3] = np.array(board["axes"])
B[:3, 3] = board["origin"]
gx, gy = board["grid_size"]
fx, fy, cx, cy, k1, k2 = data["optics"]
rig = dict(
    K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
    D=[k1, k2, 0, 0, 0],
    size=[640, 480],
    near=0.022,
    parent="shoulder_link",
)
KK = np.array(rig["K"])
W, H = rig["size"]
yy, xx = np.mgrid[:H, :W].astype("f")
warp = cv.undistortPoints(
    np.dstack((xx, yy)).reshape(-1, 1, 2), KK, np.asarray(rig["D"]), P=KK
).reshape(H, W, 2)
base = last(fk(Q0, 0))
arm_keys = dict(zip(SCENE["arm"], list(base)[:7]))


def finger(s):
    if s.startswith("robotiq_arg2f_140_"):
        return ("right_" if s.endswith(".001") else "left_") + s.split("_140_")[-1].split(".")[0]
    return s


def motion(i):
    row = rows[i]
    links = {}
    for s, k in arm_keys.items():
        links[k] = np.asarray(row["arm"][s]) @ np.linalg.inv(SCENE["arm"][s]) @ base[k]
    for s, t in row["gripper"].items():
        k = finger(s)
        sc = np.diag([1.0, 1.0, row["pad_scale"].get(s, 1.0), 1.0])
        links[k] = np.asarray(t) @ sc @ np.linalg.inv(SCENE["gripper"][s]) @ base[k]
    for k in ("tool0", "tcp"):
        links[k] = links["wrist_3_link"] @ np.linalg.inv(base["wrist_3_link"]) @ base[k]
    T = np.asarray(row["camera"]) @ delta
    return links, {K: T}, {"board": dict(pose=B), "pawn": dict(pose=np.array(row["pawn"]))}


def extract():
    ids = {int(p["source_frame"]): i for i, p in enumerate(poses)}
    assert len(ids) == len(rows) == len(poses) == 246
    original = read(ROOT / "tools/original-246.sha.json")
    pixels = [
        x.split(",")[-1].strip()
        for x in (ROOT / "tools/real.rgb24.sha").read_text().splitlines()
        if not x.startswith("#")
    ]
    src = read(ROOT / "review/inventory.json")[8]
    p = Path(src["server"])
    cap = cv.VideoCapture(str(p))
    fps = cap.get(cv.CAP_PROP_FPS)
    n = 0
    out = []
    for j in range(max(ids) + 1):
        success, frame = cap.read()
        assert success
        if j not in ids:
            continue
        i = ids[j]
        r = rows[i]
        a = poses[i]
        assert int(a["index"]) == i and abs(r["t"] - float(a["time_s"])) < 1e-6 and r["index"] == i
        assert j == round(r["t"] * fps)
        dest = D / "real" / f"real_{i:04d}.png"
        dest.parent.mkdir(exist_ok=True)
        assert cv.imwrite(str(dest), frame)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        out.append(
            dict(
                i=i,
                frame=j,
                t=r["t"],
                pts=cap.get(cv.CAP_PROP_POS_MSEC) / 1000,
                held=a["held_out"] == "True",
                phase=r["phase"],
                q1_deg=r["q1_deg"],
                tags=r["tag_count"],
                tag_error=r["tag_error"],
                cell=r["cell"],
                carrying=bool(r["carrying"]),
                match_sha=digest == original[dest.name],
                pixels_match=hashlib.sha256(frame[:, :, ::-1].tobytes()).hexdigest() == pixels[i],
                sha=digest,
                camera=motion(i)[1][K].tolist(),
            )
        )
    write(
        D / "frames.json",
        dict(
            source=src,
            rate=fps,
            rows=out,
            alignment="round(t*fps), decoded in presentation order",
            board=board,
            rig=rig,
            correction=delta.tolist(),
        ),
    )
    print(
        "extracted",
        len(out),
        "png",
        sum(x["match_sha"] for x in out),
        "pixels",
        sum(x["pixels_match"] for x in out),
        "hold",
        sum(x["held"] for x in out),
        "PTS max offset",
        max(abs(x["t"] - x["pts"]) for x in out),
    )
    cap.release()


def mesh(name, owner, v, f, diff, rough=0.34, uv=None, tex=None, smooth=False):
    import trimesh

    a = trimesh.Trimesh(np.asarray(v), np.asarray(f), process=False)
    n = a.vertex_normals[a.faces].reshape(-1, 3) if smooth else np.repeat(a.face_normals, 3, axis=0)
    corners = np.zeros((len(n), 2)) if uv is None else np.asarray(uv)[a.faces].reshape(-1, 2)
    s = np.column_stack([a.triangles.reshape(-1, 3), n, corners]).astype("f")
    return dict(
        path="/RecordedFold/" + name,
        material="board" if tex else name,
        owner=owner,
        data=s,
        diffuse=diff,
        rough=rough,
        metal=0.0,
        tex=tex,
    )


def extras():
    xy = np.asarray(board["board"])[:, :2]
    v = np.array([[x, y, z] for z in (-0.060, 0.0) for x, y in xy])
    f = [[3, 2, 1], [3, 1, 0]]
    for i in range(4):
        j = (i + 1) % 4
        f.extend([[i, j, j + 4], [i, j + 4, i + 4]])
    yield mesh("rim", "board", v, f, [0.43, 0.28, 0.145], 0.5)
    uv = (xy - [4 * gx, 4 * gy]) / [0.4325, 0.42] + 0.5
    yield mesh(
        "Veneer", "board", v[4:], [[0, 1, 2], [0, 2, 3]], [1.0, 1.0, 1.0], 0.27, uv, "Veneer.png"
    )
    head, r = board["head"]
    profile = [
        (0, 0.0117),
        (0.0015, 0.0132),
        (0.004, 0.01345),
        (0.0065, 0.0133),
        (0.009, 0.01245),
        (0.011, 0.0117),
        (0.014, 0.0096),
        (0.016, 0.0084),
        (0.021, 0.0061),
        (0.026, 0.0046),
        (0.0278, 0.0055),
        (0.029, 0.0059),
    ]
    profile += [(head + r * np.sin(t), r * np.cos(t)) for t in np.deg2rad(np.arange(-48, 90, 8))]
    profile.append((head + r, 0.00001))
    profile.sort()
    n = 48
    v = [
        [rad * np.cos(i * 2 * np.pi / n), rad * np.sin(i * 2 * np.pi / n), z]
        for z, rad in profile
        for i in range(n)
    ]
    f = []
    for j in range(len(profile) - 1):
        for i in range(n):
            x = j * n + i
            y = j * n + (i + 1) % n
            f.extend([[x, y, y + n], [y + n, x + n, x]])
    for i in range(1, n - 1):
        f.append([0, i + 1, i])
    yield mesh("pale", "pawn", v, f, [0.54, 0.41, 0.255], smooth=True)
    for r in read(ART / "markers/meshes.json"):
        r["data"] = np.asarray(r["data"], "f")
        yield r


def rawpath(mode, i):
    return D / mode / f"{i:04d}.png"


def render(mode, ids, replace=False):
    from sorbonne.gl import Raster

    cfg = Config(robot=True, cameras=(K,), chess=False)
    r = Raster(cfg, mode, False)
    r.rig = {K: rig}
    r.make([*records(cfg, {}), *extras()])
    r.lighting(light("studio" if mode == "studio" else "raster"))
    t = time.perf_counter()
    for i in ids:
        path = rawpath(mode, i)
        if path.exists() and not replace:
            continue
        a = r.capture(*motion(i))[0][K][:, :, :3]
        if a.shape[:2] != (H, W):
            a = cv.resize(a, (W, H))
        put(path, a)
    print(mode, len(ids), time.perf_counter() - t)
    r.close()


def photo(i):
    return img(D / "real" / f"real_{i:04d}.png")


def optical(mode, i):
    a = img(rawpath(mode, i))
    return cv.remap(a, warp, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def compare(mode, ids):
    tiles = []
    labels = []
    for i in ids:
        tiles.extend([photo(i), optical(mode, i)])
        labels.extend([str(i), mode])
    montage(tiles, labels, D / f"{mode}.jpg", 2, 300, 400)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "extract" in args:
        extract()
        args.remove("extract")
    ids = [0, 24, 65, 112, 180, 245]
    for mode in args:
        render(mode, range(246), True)
        compare(mode, ids)
