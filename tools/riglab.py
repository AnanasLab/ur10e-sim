"""Known-pose diagnostics of passive accessories. Traces in shoulder and side images."""

from tools.masks import *
from tools.plate import *

D = RESULT / "riglab"


def samples(tag="002259"):
    p = RESULT / "motion" / tag
    for v in read(p / "sequence.json")["rows"]:
        l = last(fk(v["q"], v["pre"]))
        c = cameras(l)
        yield v, l, c, p / "real" / f"{v['i']:02d}"


def evidence():
    samples0 = list(samples())
    static = samples0[0][1]
    ref = samples0[-1][1]
    data = {}
    for idx, l, c, p in samples0:
        i = idx["i"]
        if i not in (0, 5, 8, 11, 13, 15):
            continue
        row = {}
        for k in ("left", "right", "shoulder_down"):
            a = img(p / (k + ".png"))
            y = 300 if k != "shoulder_down" else 550
            b = a[:y].copy()
            labels = []
            for key in (
                "forearm_link",
                "wrist_1_link",
                "wrist_2_link",
                "wrist_3_link",
                "tool0",
                "left_inner_finger_pad",
                "right_inner_finger_pad",
            ):
                t = l[key]
                P = project(k, I, t[:3, 3], T=c[k])
                if P[1] < -300 or P[1] > y + 70:
                    continue
                q = tuple(np.round(P).astype(int))
                cv.circle(b, q, 4, (2, 225, 172), -1)
                cv.putText(
                    b,
                    key[:1] + (key[6:7] if key.startswith("wrist") else ""),
                    (q[0] + 5, q[1]),
                    0,
                    0.52,
                    (10, 225, 172),
                    1,
                    cv.LINE_AA,
                )
                labels.append((key, P))
            row[k] = labels
            put(D / f"{i}-{k}.jpg", b)
            if i == 15:
                put(D / f"full-{k}.jpg", a)
        data[i] = row
    print("full pose")
    for k in ("forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link", "tool0"):
        print(k, np.round(np.linalg.inv(ref["tool0"]) @ ref[k], 3).tolist())
    write(D / "proj.json", plain(data))
    for k in ("left", "right", "shoulder_down"):
        a = [img(D / f"{j}-{k}.jpg") for j in (0, 5, 8, 11, 13, 15)]
        montage(
            a,
            [str(j) for j in (0, 5, 8, 11, 13, 15)],
            D / (k + ".jpg"),
            2 if k == "shoulder_down" else 3,
            237 if k == "shoulder_down" else 206,
            826 if k == "shoulder_down" else 440,
        )


if __name__ == "__main__":
    evidence()
