"""Estimate the opening as scene input, from a wrist-only gripper mask.
No adjustment of calibration, framing or radiometry on the held-out streams."""

from tools.capture import *
from scipy.ndimage import gaussian_filter1d

p = np.array(list(itertools.product([-0.0135, 0.0135], [-0.0325, 0.0325], [-0.00375, 0.00375])))


@lru_cache(None)
def templates():
    f = fk(np.tile(Q0, (256, 1)), np.arange(256))
    a = []
    for pre in range(256):
        hulls = [
            cv.convexHull(
                project(
                    "wrist", f[k + "_inner_finger_pad"][pre], p, T=np.array(SCENE["cams"]["wrist"][0])
                )
                .round()
                .astype("i")
            ).reshape(-1, 2)
            for k in ["left", "right"]
        ]
        masks = [cv.fillConvexPoly(np.zeros((250, 810), "u1"), h - [280, 470], 1) for h in hulls]
        bounds = []
        for i, m in enumerate(masks):
            y = int(np.where(m)[0].min())
            yy = np.arange(y + 9, y + 49, 2)
            inside = m[yy].argmax(1) if i else (m.shape[1] - 1 - m[yy, ::-1].argmax(1))
            outside = m[yy].argmax(1) if not i else (m.shape[1] - 1 - m[yy, ::-1].argmax(1))
            bounds.append(np.column_stack([yy + 470, inside + 280, outside + 280]))
        a.append((hulls, bounds, gap({k: v[pre] for k, v in f.items()}) * 1000))
    return a


def fit(img):
    samples = templates()
    z = img.mean(2)
    s = np.array([r[1] for r in samples]).reshape(-1, 2, 20, 3)
    y = s[:, :, :, 0]
    x = s[:, :, :, 1]
    o = s[:, :, :, 2]
    grid = np.arange(-15, 16, 2)
    side = np.array([1, -1])[None, :, None]

    def score(i, j):
        a = z[y + j, x + i + side * 7] - z[y + j, x + i - side * 7]
        b = z[y + j, o + i - side * 7] - z[y + j, o + i + side * 7]
        contrast = z[y + j, (x + o) // 2 + i].mean((1, 2))
        return (
            0.43 * np.clip(a, -30, 92).mean((1, 2))
            + 0.42 * np.clip(b, -30, 92).mean((1, 2))
            - 0.15 * contrast
            - 0.025 * (i * i + j * j)
        )

    values = np.stack([score(i, j) for i in grid for j in grid])
    ty, pre = np.unravel_index(values.argmax(), values.shape)
    valid = np.where(values.max(0) > values.max() - 3.5)[0]
    dx = int(grid[ty // len(grid)])
    dy = int(grid[ty % len(grid)])
    test = img.copy()
    for h in samples[pre][0]:
        cv.polylines(test, [h + np.array([dx, dy], "i")], True, (12, 248, 255), 1, cv.LINE_AA)
    return dict(
        pre=int(pre),
        gap_mm=samples[pre][2],
        score=values.max(),
        score_range_mm=[samples[valid[-1]][2], samples[valid[0]][2]],
        shift_xy=[dx, dy],
    ), test


def groups():
    pages = []
    labels = []
    all = {}
    for id, folder in GAMES.items():
        src = real("wrist", folder)
        d, a = fit(src)
        all[id] = d
        labels.append(f"{id} {d['pre']} {d['gap_mm']:.2f} mm")
        pages.append(a[487:665, 280:1090])
        print(id, d)
    montage(pages, labels, REF / "opening.jpg", 2, 134, 610)
    write(REF / "opening.json", all)


if __name__ == "__main__":
    groups()
