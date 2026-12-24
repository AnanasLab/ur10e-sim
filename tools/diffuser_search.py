"""Select acrylic transport with no pixel reuse at run time, on the two training groups only."""

from tools.studio_fit import *
from tools import studio_fit as base

P = F / "ceiling"


def configs():
    ref = read(F / "studio" / "selected.json")
    yield "five", ref
    a = [q["peak"] for q in read(P / "estimate.json")]
    m = dict(
        ref,
        studioDiffusers=a,
        studioMirror=False,
        studioThrough=[0.22, 0.55, 0.0, 0.0],
        studioDiffuserTrim=[1.57, 1.21, 0.85, 0.82],
    )
    yield "initial", m
    for i, x in enumerate(qmc.Halton(15, seed=55647).random(96).tolist()):
        u = deepcopy(m)
        u["studioDiffuserTrim"] = [
            0.91 + 1.77 * x[0],
            0.72 + 1.2 * x[1],
            0.32 + 1.16 * x[2],
            0.42 + 0.85 * x[3],
        ]
        u["studioThrough"] = [0.58 * x[4], 0.12 + 2.25 * x[5], 0.25 * x[6], 0.44 * x[7]]
        u["studioBase"] = [
            0.923 + 0.076 * x[8],
            0.12 + 0.32 * x[9],
            0.5 + 2.4 * x[10],
            0.51 + 0.50 * x[11],
        ]
        u["studioWall"][1] = 0.055 + 0.28 * x[12]
        u["studioWall"][2] = 0.44 + 2.18 * x[13]
        u["studioMirror"] = bool(x[14] > 0.65)
        yield f"fit-{i:03d}", u


def local(x, ref, m, k, g):
    use = cv.erode((m == 5).astype("u1"), np.ones((7, 7), "u1")).astype(bool)
    a = luma(ref)
    b = luma(x)
    high = (a > 184) & use
    mae = lambda q: float(cv.mean(cv.absdiff(a, b), q.astype("u1"))[0])
    x0 = int(0.42 * a.shape[1])
    x1 = int(0.66 * a.shape[1])
    rr = use.copy()
    rr[:, 0:x0] = False
    rr[:, x1:] = False
    bright = ((a > 184) | (b > 184)) & use
    return dict(
        peak=mae(high),
        both=mae(bright),
        center=mae(rr),
        area_real=int(high.sum()),
        area=int(((b > 184) & use).sum()),
    )


def obj(q):
    s = q["scores"]
    front = s["wrist"]
    return (
        q["obj"]
        + 0.041 * np.mean([v["both"] for v in s.values()])
        + 0.033 * front["peak"]
        + 0.075 * front["center"]
    )


def search():
    base.D = P / "sweep"
    base.D.mkdir(exist_ok=True, parents=True)
    b = Fit("studio")
    b.material_test = local
    nums = []
    try:
        for tag, u in configs():
            q = b.test(tag, u, False, tag in ("five", "initial"))
            q["score"] = obj(q)
            nums.append(q)
        nums.sort(key=lambda q: q["score"])
        write(P / "off.json", plain(nums))
        paired = []
        for q in nums[:12] + [j for j in nums[12:] if j["tag"] == "five"]:
            v = b.test(q["tag"], q["p"], True, True)
            paired.append(
                dict(score=float(0.55 * q["score"] + 0.45 * obj(v)), tag=q["tag"], off=q, on=v)
            )
        paired.sort(key=lambda x: x["score"])
        write(P / "joint.json", plain(paired))
        a = paired[0]
        u = a["off"]["p"]
        write(P / "chosen.json", u)
        for tag, p in [("chosen", u), ("toggle", dict(u, studioMirror=not u["studioMirror"]))]:
            for led in (False, True):
                b.test(tag, p, led, True)
        for k in C:
            tiles = []
            labels = []
            for g, on in zip(TRAIN, ("off", "on")):
                tiles.append(b.refs[k, g])
                labels.append("reference " + on)
                for name in ("five", "chosen", "toggle"):
                    tiles.append(img(base.D / name / on / (k + ".png")))
                    labels.append(name)
            montage(tiles, labels, P / (k + ".jpg"), 4, 238 if k in C[:2] else 312, 420)
        for t in (a, next(q for q in paired if q["tag"] == "five")):
            for m in ["off", "on"]:
                s = t[m]["scores"]["wrist"]
                print(
                    "relative",
                    m,
                    t["tag"],
                    round(t["score"], 3),
                    [round(s[j], 2) for j in ("table", "peak", "both", "center", "area_real", "area")],
                )
    finally:
        b.close()


if __name__ == "__main__":
    search()
