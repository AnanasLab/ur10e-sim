"""Fit one board BRDF and finite sources to training cells and reflected strip edges only."""

from tools.plate import *
from sorbonne.light import reference
from scipy.special import erf
from scipy.optimize import least_squares

row, col = np.indices((4, 8))
row += 2
valid = ~np.isin(col, [2, 5])
black = (row + col) % 2 == 0
P = np.stack([(col - 3.5) * 0.04423, (row - 3.5) * 0.04454, 0 * row], 2)
WORLD = P @ B0[:3, :3].T + B0[:3, 3]
N = B0[:3, 2]


def reflect(k):
    V = WORLD - np.array(RIG[k]["T_reference"])[:3, 3]
    V -= 2 * (V @ N)[:, :, None] * N
    return V / np.linalg.norm(V, axis=2, keepdims=True)


H = np.stack([reflect(k) for k in C])


def gaussian_rectangle(delta, size, width):
    # Approximation of angular specular spread by a normalized rectangle convolution.
    return np.prod(
        0.5
        * (
            erf((delta + 0.5 * size) / (np.sqrt(2) * width[..., None]))
            - erf((delta - 0.5 * size) / (np.sqrt(2) * width[..., None]))
        ),
        axis=-1,
    )


def lobe(L, r):
    acc = 0.0
    for x, y, z, w, h, p in L:
        t = (z - WORLD[:, :, 2]) / H[:, :, :, 2]
        X = WORLD[:, :, :2] + t[:, :, :, None] * H[:, :, :, :2] - [x, y]
        k = gaussian_rectangle(X, np.array([w, h]), r * r * t * 1.52)
        acc += k * p / (w * h * 48.0)
    return acc


def reflected_led(camera, rows, surface=True):
    P = np.asarray(rows, float)
    if surface:
        n = np.array(TABLE["Q"])[:, 2]
        A = np.array(TABLE["center"])
        P = P - 2 * ((P - A) @ n)[:, None] * n
    return project(camera, I, P)


def strip_res(pts, xyz, mode):
    a = reflected_led("wrist", xyz)
    diff = a[1] - a[0]
    normal = diff[::-1] * [-1, 1] / np.linalg.norm(diff)
    residual = (np.array(pts) - a[0]) @ normal
    if mode == "h":
        residual = np.r_[residual, (np.array(pts[:1]) - a[:1]).flatten() / 1.6]
    return residual


def fit_strips(f):
    # Manually sampled centre lines of bright reflections, fit to CAD with a tolerance.
    samples = [
        [[435, 219], [470, 220], [522, 222], [567, 223], [586, 224]],
        [[265, 114], [300, 136], [355, 169], [409, 202], [432, 218]],
        [[963, 192], [992, 177], [1031, 158], [1071, 139]],
    ]
    init = np.array(
        [
            [-0.0085, -1.1171, 1.1169, 1.4197],
            [-0.7068, -1.1154, 0.4945, 1.249],
            [0.6987, -1.1209, 0.4945, 1.249],
        ]
    )

    def pts(x):
        a, b, c = x
        return [
            [[a[0] + a[3] / 2, a[1], a[2]], [a[0] - a[3] / 2, a[1], a[2]]],
            [
                [b[0] + 0.0074, b[1] - 0.0028, b[2] - b[3] / 2],
                [b[0] - 0.0074, b[1] + 0.0028, b[2] + b[3] / 2],
            ],
            [
                [c[0] + 0.0012, c[1] + 0.0008, c[2] - c[3] / 2],
                [c[0] - 0.0012, c[1] - 0.0008, c[2] + c[3] / 2],
            ],
        ]

    print("CAD projections", np.round([reflected_led("wrist", v) for v in pts(init)], 1))

    # q at reference looks in -X, increasing pixel X may be world -X.
    def match(x):
        strips = pts(x)
        strips = [strips[0], strips[2], strips[1]]
        return np.hstack(
            [strip_res(s, p, "h" if not i else "v") for i, (s, p) in enumerate(zip(samples, strips))]
        )

    sd = np.array(
        [[0.005, 0.005, 0.004, 0.003], [0.004, 0.005, 0.006, 0.003], [0.004, 0.005, 0.006, 0.003]]
    )

    def residual(d):
        return np.r_[match(init + d.reshape(3, 4) * sd) / 1.8, d]

    res = least_squares(residual, np.zeros(12), bounds=(-2, 2), loss="soft_l1")
    fitted = init + res.x.reshape(3, 4) * sd
    f["ledPoints"] = fitted.tolist()
    print("Offsets", np.round(fitted - init, 4))
    print("Line errors px", match(init).round(1), match(fitted).round(1))
    return dict(
        observed=samples,
        before=match(init).tolist(),
        after=match(fitted).tolist(),
        projected=[reflected_led("wrist", v).tolist() for v in pts(fitted)],
        source="002259/wrist",
        method="3 line families on the reflected table plane, 2 px soft loss and endpoints",
    )


def fit_lamps():
    f = reference()
    led = fit_strips(f)
    # Distinct lights are identified most strongly by wrist and shoulder.
    # Preserve the measured height. Weights/widths of distant lamps carry strong priors.
    L0 = np.array(f["lights"])
    prior = np.array(
        [
            [0.125, 0.125, 0.18, 0.18, 0.26],
            [0.18, 0.18, 0.14, 0.18, 0.27],
            [0.22, 0.22, 0.15, 0.15, 0.36],
            [0.18, 0.18, 0.15, 0.15, 0.35],
            [0.13, 0.14, 0.10, 0.03, 0.35],
        ]
    )

    def model(y):
        L = L0.copy()
        q = y[:25].reshape(5, 5)
        L[:, [0, 1, 3, 4]] += q[:, :4] * prior[:, :4]
        L[:, 5] *= np.exp(q[:, 4] * prior[:, 4])
        return L, 0.2685 + 0.035 * y[25], 0.32375 * np.exp(0.32 * y[26])

    obs = np.array([[cells(real(k, mode), k)[2:6].mean(2) for k in C] for mode in [OFF, ON]])

    # Fit camera-specific dark and light pigment levels. The spatial curve is shared.
    def predict(y):
        L, r, s = model(y)
        spec = lobe(L, r) * s / 0.32375
        # Nuisance radiometric parameters for estimating shape only.
        off = y[27:43].reshape(2, 4, 2) * [14.0, 15.0] + np.array(
            [[[64, 195], [78, 208], [80, 228], [57, 185]], [[57, 183], [67, 189], [72, 213], [63, 215]]]
        )
        offset = np.where(black, off[:, :, 0, None, None], off[:, :, 1, None, None])
        z = np.array([[87, 77, 65, 56], [68, 58, 50, 45]])[:, :, None, None]
        return offset + np.where(black, 1.0, 0.51) * z * spec

    def fun(y):
        pred = predict(y)
        # Exclude two columns from both modes. Keep both camera series disjoint from test.
        return np.r_[
            (
                (pred - obs)[:, :, valid]
                * np.array([[1.25, 1.0, 0.55, 0.55], [0.55, 0.6, 0.35, 0.35]])[:, :, None]
            ).ravel()
            / 9.0,
            y,
        ]

    p0 = np.zeros(43)
    sol = least_squares(fun, p0, bounds=(-2.2, 2.2), loss="soft_l1", max_nfev=70)
    L, r, s = model(sol.x)
    f.update(lights=L.tolist(), rough=float(r), spec=float(s), coatRoughness=float(r * 0.85))
    f.update(iso=10.0, ledERP=195000.0, ledWidth=0.011, ledEmission=600.0)
    print("model", L.round(3), r, s)
    fits = []
    for z in [p0, sol.x]:
        e = abs(predict(z) - obs)
        stats = {
            k: e[:, :, mask].mean(2).round(3).tolist()
            for k, mask in zip(("train", "reserved"), (valid, ~valid))
        }
        print("profile", stats)
        fits.append(stats)
    write(
        F / "analytic.json",
        dict(
            led=led,
            lights=f,
            scores=fits,
            prediction=predict(sol.x).tolist(),
            observed=obs.tolist(),
            prior=L0.tolist(),
            rays=H.tolist(),
            fit="off plus on brightness profiles with independent offsets; artificial LED model fitted separately",
        ),
    )
    return f


if __name__ == "__main__":
    fit_lamps()
