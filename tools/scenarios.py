"""Paired images and layouts. Only scene inputs are estimated in held-out games."""

from tools.capture import *
from tools.gap_image import fit
from sorbonne.cycles import plain
from pathlib import Path

SETS = RESULT / "cases"
FITS = ("000622", "002259")
CLEAN = ("001548", "003656", "001548b", "003656b")
EXTRA = ("212636", "221651", "004215", "004215b", "191536", "234932")
ALL = (*FITS, *CLEAN, *EXTRA)
LED = set(["001548", "002259", "003656", "004215"])
z = np.array(TABLE["Q"])[:, 2]
p0 = np.array(TABLE["center"])


def horizontal(t, h):
    a = t[:3, 0]
    b = np.cross(z, a)
    b /= np.linalg.norm(b)
    y = t.copy()
    y[:3, :3] = np.column_stack([np.cross(b, z), b, z])
    y[:3, 3] += z * (h - z @ (t[:3, 3] - p0))
    return y


def pose_for(d, calib=False):
    if calib:
        return dict(board=B0, clock=SCENE["clock"], pieces=SCENE["pieces"], objects=[])
    w = read(REF / OFF / "position.json")
    trans = B0 @ np.linalg.inv(np.array(w["B"]))
    t = horizontal(trans @ np.array(d["B"]), 0.0301)
    c = np.linalg.inv(np.array(d["B"])) @ np.array(d["C"])
    clock = horizontal(t @ c, 0.0)
    prop = []
    # In the two cluttered captures only the first two entries are real pawns.
    # Other detections are a duplicate or are located on unrelated visible objects.
    for i, v in enumerate(d.get("stock", [])[:2]):
        s = v["symbol"]
        A = t @ mat([v["x"], v["y"], -0.0301 + 0.00005], R.from_euler("z", v["yaw"]).as_quat())
        prop.append(
            dict(
                name="stock" + str(i),
                kind="piece",
                symbol=s,
                pose=A,
                mass=float(PIECES[s.lower()]["inertia"]["mass"]),
            )
        )
    return dict(board=t, clock=clock, pieces=d["pieces"], objects=prop)


def static(id):
    key = id[:6]
    j = int(id.endswith("b"))
    tgt = SETS / id
    tgt.mkdir(exist_ok=True, parents=True)
    tag = "fit" if id in FITS else "test" if id in CLEAN else "extra"
    shot = {}
    video = None
    notes = []
    origin = {}
    if key == "191536":
        f = next((CHESS / "runs" / ("real-20261211-" + key)).glob("[0-9]*.json"))
        rgb = {}
        for i, k in enumerate(["wrist", "shoulder_down", "right", "left"]):
            file = f.with_name(f.stem + "-" + str(i) + ".jpg")
            rgb[k] = load_frame(k, img(file), flip=i >= 2)
            origin[k] = str(file)
        notes.append(
            "Nearby photos only. 191718 contains no video from which to recover an image. Rotation and profile conversion on sides. No acquisition clocks."
        )
    else:
        g = Game(key)
        video = g.name
        if key == "234932":
            f = next((CHESS / "runs/real-20261211-234855").glob("[0-9]*.json"))
            notes.append(
                "Clutter, two pieces outside the board. The other loose items and the people are not modelled. Approximate pose from the nearby image packet."
            )
        else:
            f = g.position[j]
            assert np.max(abs(np.array(g.plan()["q"][0]) - Q0)) < 1e-8
        if key in FITS:
            rgb = {k: real(k, video) for k in C}
            if key == "000622":
                origin = {k: str(ATLAS / "outputs/Four" / f"{k}-real.png") for k in C}
                shot = dict(
                    shots={k: g.nearest(SYNC[g.name]["views"][k]["initial_s"] - g.time0, k) for k in C}
                )
                notes.append(
                    "Four PNGs are compared to first decoded frames. Per-camera matching is approximate, particularly on the sides."
                )
            else:
                shot = dict(
                    shots={
                        k: g.nearest(SYNC[g.name]["views"][k]["monotonic_s"] - g.time0, k) for k in C
                    }
                )
                notes.append(
                    "Synced reference group used during light selection. Precedes the first snapshot."
                )
            shot["span_ms"] = 1000 * np.ptp([r["t"] for r in shot["shots"].values()])
        else:
            if j:
                assert len(g.snap) == len(g.position)
            shot = g.select(g.snap[j], 0.18)
            rgb = g.rgb(shot)
        if not origin:
            origin = {k: str(g.path / (VIEWS[k] + ".mp4")) for k in C}
    d = read(f)
    given = pose_for(d, key == "000622")
    gap_input, mark = fit(rgb["wrist"])
    pre = gap_input["pre"]
    # Round only unidentifiable, saturated endpoints. Do not shift the images.
    if pre <= 6:
        pre = 0
    if pre >= 220:
        pre = 227
    if d.get("pressed") in ("left", "right"):
        given["clock_pressed"] = d["pressed"]
    given.update(pre=int(pre), q=Q0)
    if key == "000622":
        given["pre"] = 0
    cfg = Config(chess=True, led=key in LED)
    specs = objects(cfg, given)
    notes.append(
        "Gripper opening is an estimated scene input. The image shift in the fit record is only a diagnostic."
    )
    marker = (
        "reference from 001.plan"
        if key not in ("191536", "234932") and j == 0
        else "assumed overview pose (not measured)"
    )
    B = np.array(given["board"])
    for k in C:
        put(tgt / (k + ".png"), rgb[k])
    put(tgt / "mask.jpg", mark[470:685, 287:1090])
    ss = plain(
        dict(
            id=id,
            video=video,
            images=origin,
            split=tag,
            source=str(f),
            q_source=marker,
            led=cfg.led,
            shot=shot,
            placement=given,
            opening=gap_input,
            notes=notes,
            board_offset_mm=1000 * np.linalg.norm(B[:3, 3] - B0[:3, 3]),
            angle_deg=float(np.rad2deg(np.arccos(np.clip(B[:3, 0] @ B0[:3, 0], -1, 1)))),
            pieces={k: p["symbol"] for k, p in d["pieces"].items()},
            pressed=d.get("pressed"),
            count=len(specs),
            rejected_stock=d.get("stock", [])[2:],
        )
    )
    print(
        id,
        "pre",
        pre,
        "board shift",
        round(ss["board_offset_mm"], 2),
        "deg",
        round(ss["angle_deg"], 2),
        "count",
        ss["count"],
        "t",
        round(shot.get("span_ms", 0), 2),
    )
    write(tgt / "case.json", ss)
    return ss


def case(id):
    return read(SETS / id / "case.json")


def run():
    SETS.mkdir(exist_ok=True)
    cases = [static(id) for id in ALL]
    write(SETS / "index.json", cases)
    for k in C:
        tiles = []
        labels = []
        for r in cases:
            id = r["id"]
            B = np.array(r["placement"]["board"])
            a = img(SETS / id / (k + ".png"))
            poly = project(
                k, B, [[x * 0.21625, y * 0.21, 0] for x, y in [(-1, 1), (1, 1), (1, -1), (-1, -1)]]
            )
            cv.polylines(
                a, [poly.round().astype("i")], True, (12, 249, 193), 1 if k in C[2:] else 3, cv.LINE_AA
            )
            tiles.append(a)
            labels.append(id)
        montage(tiles, labels, SETS / (k + ".jpg"), 4, 166 if k in C[:2] else 222, 296)


if __name__ == "__main__":
    run()
