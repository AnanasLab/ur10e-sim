"""Visual accessory clearance and mounting audit over the recorded inverse transforms."""

from tools.wires import *
from tools.folded import motion


def groups():
    yield "Four", [last(fk(Q0, 0))]
    for tag in ("002259", "003656", "001548", "212636"):
        yield tag, [x[1] for x in samples(tag)]
    yield "folded", [motion(i)[0] for i in range(246)]


def main():
    a = pose("shoulder_down", 11)[0]
    A = a["tool0"]
    for par in ("wrist_2_link", "wrist_1_link", "forearm_link"):
        p = read(D / "compensated" / par / "info.json")
        f = np.array(p["mm"]) * 0.001
        print("parent", par)
        for k, pt in (
            ("wrist_2_link", np.array([0.037, 0.018, -0.054])),
            ("forearm_link", np.array([0.068, 0.235, -0.138])),
        ):
            b = np.linalg.inv(a[k]) @ A @ np.r_[pt, 1.0]
            first = np.linalg.inv(a[par]) @ A @ np.r_[pt, 1.0]
            for name, l in groups():
                dist = 1.0e3 * np.array([(w[k] @ b - w[par] @ first)[:3] for w in l])
                print(
                    k[:3],
                    name,
                    np.round(np.percentile(np.linalg.norm(dist, axis=1), [0, 50, 100]), 1),
                    end=" ",
                )
            print("anchor", np.round(b, 4))
    a0 = np.linalg.inv(A)
    for k in ("forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"):
        print(k, np.round(a0 @ a[k], 3).tolist())


if __name__ == "__main__":
    main()
