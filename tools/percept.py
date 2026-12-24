"""Reference image metrics. Poses come only from the acquisition layout, not the evaluated pixels."""

from tools.masks import *
from tools.strip import profile
from tools.floorlamp import residual, ROIS
from functools import lru_cache


def luma(x):
    return cv.cvtColor(x, cv.COLOR_RGB2GRAY)


def mean(x):
    return float(np.mean(x)) if np.size(x) else None


def ssim(Y, Z):
    # Luminance SSIM, 11x11 sigma=1.5, maximum 960-pixel axis.
    def smaller(x):
        return (
            cv.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv.INTER_AREA)
            if x.shape[1] > 960
            else x
        )

    def blur(x):
        return cv.GaussianBlur(x, (11, 11), 1.5)

    x = smaller(Y).astype("f")
    y = smaller(Z).astype("f")
    a = blur(x)
    b = blur(y)
    return float(
        np.mean(
            (2 * a * b + 6.5025)
            * (2 * (blur(x * y) - a * b) + 58.5225)
            / ((a * a + b * b + 6.5025) * (blur(x * x) + blur(y * y) - a * a - b * b + 58.5225))
        )
    )


def edges(y):
    g = cv.GaussianBlur(y, (5, 5), 0.9)
    a = cv.Canny(g, 38, 91, L2gradient=True)
    b = cv.dilate(a, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    return a != 0, b != 0


def boundary(ref, sim, zone):
    a, b = ref
    c, d = sim
    x = a & zone
    y = c & zone
    ar, br = cv.countNonZero(x.view("u1")), cv.countNonZero(y.view("u1"))
    if ar < 8:
        return None
    r = cv.countNonZero((x & d).view("u1")) / ar
    p = cv.countNonZero((y & b).view("u1")) / max(1, br)
    return 2 * r * p / max(p + r, 1.0e-5)


def ring_at_board(q, k, actual, sim, m):
    # Intensity change between two strips on the visible floor 7 and 36 mm
    # from each edge. Also sensitive to floor reflections, not pure shadow.
    B = q["B"]
    p = B @ mat([0, 0, -0.0301])
    t = np.linspace(-0.184, 0.184, 75)
    pts = np.zeros((4, 2, len(t), 3))
    s = np.array([0.007, 0.036])[:, None]
    pts[0, :, :, 0] = -0.21625 - s
    pts[1, :, :, 0] = 0.21625 + s
    pts[:2, :, :, 1] = t
    pts[2, :, :, 1] = -0.21 - s
    pts[3, :, :, 1] = 0.21 + s
    pts[2:, :, :, 0] = t
    uv = project(k, p, pts, True, q["cams"][k]).reshape(-1, len(t), 2).astype("f")
    good = cv.remap(m, uv, None, cv.INTER_NEAREST).reshape(4, 2, -1) == 5
    use = good.all(axis=1)

    def drop(gray):
        a = (
            cv.remap(cv.GaussianBlur(gray, (5, 5), 1.0), uv, None, cv.INTER_LINEAR)
            .reshape(4, 2, -1)
            .astype("f")
        )
        return (a[:, 1] - a[:, 0])[use]

    x, y = drop(actual), drop(sim)
    if len(x) < 8:
        return {}
    return dict(
        shadow_count=len(x), drop_real=mean(x), drop_render=mean(y), shadow_mae=mean(abs(x - y))
    )


def local_rim(q, k, labels, y, z):
    # Floor band adjacent to board/clock silhouettes, including visible sides.
    # This projected signal is not a decomposition into direct and indirect light.
    scale = 2 if k in C[:2] else 1
    objects = (labels >= 1) & (labels <= 4)
    dist = cv.distanceTransform(np.uint8(~objects), cv.DIST_L2, 3)
    small = (labels == 5) & (dist > 2.0 * scale) & (dist < 5.0 * scale)
    large = (labels == 5) & (dist > 9.0 * scale) & (dist < 16.0 * scale)
    if min(small.sum(), large.sum()) < 100:
        return {}

    def metric(a):
        return float(np.median(a[large]) - np.float32(np.median(a[small])))

    a, b = metric(y), metric(z)
    return dict(rim_real=a, rim_sim=b, rim_error=abs(a - b))


def figure_contrast(q, k, ids, a, b):
    # Neighboring figures may hide a pawn. Require at least 14 projected visible
    # pixels. Contrasts refer to the central half of the covered intensities.
    valid = []
    contrast = []
    black = []
    white = []
    piece_mae = []
    for j, (nm, prop) in enumerate(q["specs"].items(), 100):
        if prop["kind"] != "piece":
            continue
        pos = project(k, prop["pose"], np.array([0, 0, 0.03]), True, q["cams"][k])
        w = int(150 if a.shape[1] > 900 else 66)
        u, v = np.int32(np.round(pos))
        z = np.s_[max(0, v - w) : max(0, v + w), max(0, u - w) : max(0, u + w)]
        mask = ids[z] == j
        if mask.sum() < 14:
            continue
        ys = [float(np.median(im[z][mask])) for im in [a, b]]
        if prop["symbol"].isupper():
            white.append(ys)
        else:
            black.append(ys)
        valid.append(ys)
        piece_mae.append(abs(ys[0] - ys[1]))
    if not valid or not white or not black:
        return dict(figures=len(valid))
    cw = np.median(white, axis=0)
    cb = np.median(black, axis=0)
    # A color-order statistic checks dark-vs-light separation without a fixed exposure.
    auc = np.mean(np.array(white)[:, None, :] > np.array(black)[None, :, :], axis=(0, 1))
    return dict(
        figures=len(valid),
        white_real=cw[0],
        white_render=cw[1],
        black_real=cb[0],
        black_render=cb[1],
        contrast_real=cw[0] - cb[0],
        contrast_render=cw[1] - cb[1],
        auc_real=auc[0],
        auc_render=auc[1],
        fig_bias_mae=mean(piece_mae),
    )


def cell_error(q, k, a, b, m):
    # Only sample visible empty central squares. C and F excluded during response fitting.
    B = q["B"]
    T = q["cams"][k]
    args = dict(B=B, T=T, ret_pix=True)
    u, v = cells(a, k, **args), cells(b, k, **args)
    flags = cells(cv.cvtColor(m, cv.COLOR_GRAY2RGB), k, **args)[..., 0]
    ok = (flags == 1).mean((2, 3)) > 0.92
    ok[[0, 1, 6, 7], :] = False
    r, t = [np.median(w, axis=(2, 3))[ok] for w in (u, v)]
    if not len(r):
        return dict(cells=0)
    diff = np.linalg.norm(lab(r) - lab(t), axis=1)
    sel = np.isin(np.nonzero(ok)[1], [2, 5])
    return dict(
        cells=len(r),
        cell_rgb=mae(r, t),
        cell_de76=mean(diff),
        cell_p90=float(np.percentile(diff, 90)),
        cf_count=int(sel.sum()),
        cf_de76=mean(diff[sel]),
    )


def photometry(k, q, a, b, raw=None):
    m, ids = load(q["id"], k)
    assert a.dtype == b.dtype == "uint8" and a.shape == b.shape == (*m.shape, 3), (
        q["id"],
        k,
        a.shape,
        b.shape,
        m.shape,
    )
    Y, Z = luma(a), luma(b)
    error = cv.absdiff(a, b)
    out = dict(
        mae=mean(error),
        ssim=ssim(Y, Z),
        real_y=mean(Y),
        render_y=mean(Z),
        real_sd=float(Y.std()),
        render_sd=float(Z.std()),
        real_clip=mean(Y >= 249),
        render_clip=mean(Z >= 249),
        real_0=mean(Y <= 5),
        render_0=mean(Z <= 5),
        real_wb=np.array(cv.mean(a)[:3]),
        render_wb=np.array(cv.mean(b)[:3]),
    )
    ea, eb = edges(Y), edges(Z)

    def roi(name, u, edge=False):
        if u.sum() < 64:
            return
        z = u.astype("u1")
        out[name + "_mae"] = float(np.mean(cv.mean(error, mask=z)[:3]))
        if edge:
            out[name + "_edge"] = boundary(ea, eb, cv.dilate(z, np.ones((7, 7), "u1")) != 0)

    chess = (m >= 1) & (m <= 4)
    stand = (m == 5) | (m == 6) | (m == 7) | (m == 11)
    foreground = m != 0
    roi("fg", foreground, True)
    roi("bg", ~foreground)
    roi("chess", chess, True)
    roi("stand", stand, True)
    roi("board", m == 1, True)
    roi("piece", (m == 2) | (m == 3), True)
    roi("clock", m == 4, True)
    roi("base", m == 5)
    roi("wall", (m == 6) | (m == 11), True)
    roi("clear", m == 11)
    roi("arm", (m == 8) | (m == 9), True)
    roi("pad", m == 9, True)
    roi("led", m == 10)
    if raw is not None:
        corr = lens(raw, k)
        out.update(
            raw_mae=mean(cv.absdiff(a, raw)),
            lens_mae=mean(cv.absdiff(a, corr)),
            raw_y=mean(luma(raw)),
            raw_std=float(luma(raw).std()),
            raw_clip=mean(luma(raw) > 248),
            raw_edge=boundary(ea, edges(luma(raw)), chess),
            lens_edge=boundary(ea, edges(luma(corr)), chess),
            lens_fg=mean(cv.mean(cv.absdiff(a, corr), mask=foreground.astype("u1"))[:3]),
        )
    out.update(figure_contrast(q, k, ids, Y, Z))
    out.update(cell_error(q, k, a, b, m))
    out.update(ring_at_board(q, k, Y, Z, m))
    out.update(local_rim(q, k, m, Y, Z))
    if k in ROIS:
        vals = residual(b, a, k)
        r, t = vals["observed"], vals["predicted"]
        out.update(
            glare_area=r[2],
            glare_pred=t[2],
            glare_relative=vals["relative_area_error"] if r[2] > 100 else None,
        )
        if min(t[2], r[2]) > 100:
            out.update(glare_delta_px=float(np.linalg.norm(np.array(r[:2]) - t[:2])))
    if q["led"] and (k in ("left", "right") or k == "wrist" and q["split"] != "motion"):
        real, sim = profile(a, k), profile(b, k)
        for tag in ["spread", "area", "center"]:
            out["line_" + tag + "_real"] = real[tag]
            out["line_" + tag + "_sim"] = sim[tag]
    return plain(out)
