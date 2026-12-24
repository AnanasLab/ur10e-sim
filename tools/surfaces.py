"""Calibrate visible optics of the shields and rear supports.

The shape and registration are kept fixed. Each support gets a narrow scan
across the entire dark strip and both sides of the translucent acrylic.
"""

from tools.masks import *
from tools.screws import *
from tools.score import CASES
from sorbonne.light import light
from sorbonne.render import CameraResponse
from sorbonne.optics import Response
from scipy.stats import qmc
import itertools, time

DEST = F / "surfaces"
TRAIN = ("000622", "002259")


@lru_cache(None)
def convert(mode, led, k):
    stem = mode + ("-on" if led else "-off")
    fn = CameraResponse(k)
    fn.lut = np.ascontiguousarray(read(ART / "response" / (stem + ".json"))[k], "u1")
    extra = ART / "optics" / (stem + ".json")
    fix = read(extra) if extra.exists() else {}
    return Response(fn, fix[k]) if fix.get(k) else fn


@lru_cache(None)
def sample_grid():
    # Project actual support centres onto the inner face. This is a geometric
    # diagnostic, independent of vertex indices in any of the renderers.
    lines = []
    for r in props():
        m = re.fullmatch("holder_(near|far|robot|outside)_([0-9]+)", Path(r["path"]).name)
        if not m:
            continue
        side = m.group(1)
        t, u, n, d = frame(side)
        a = r["data"][:, :3].astype(float)
        center = 0.5 * ((a @ t).max() + (a @ t).min()) * t
        center += 0.5 * ((a @ u).max() + (a @ u).min()) * u + n * d
        xx = np.arange(-42, 43, 3) * 0.001
        yy = np.arange(-72, 73, 4) * 0.001
        lines.append(
            dict(
                id=m.group(0),
                side=side,
                n=n,
                grid=center + t * xx[None, :, None] + u * yy[:, None, None],
            )
        )
    assert len(lines) == 16
    return lines


def groups(q, k, labels):
    pos = q["cams"][k][:3, 3]
    H, W = labels.shape
    for v in sample_grid():
        x = v["grid"]
        center = x.mean((0, 1))
        if (pos - center) @ v["n"] < 0.10:
            continue
        uv = project(k, I, x, T=q["cams"][k]).astype("f")
        u, h = uv.transpose(2, 0, 1)
        mask = (u > 1) & (u < W - 2) & (h > 1) & (h < H - 2)
        visible = cv.remap(labels, uv, None, cv.INTER_NEAREST)
        ok = mask.all(1) & (np.isin(visible, [6, 7, 11]).mean(1) > 0.72)
        if ok.sum() >= 5:
            yield v["id"], uv[ok]


def specs(a, lines):
    out = {}
    for name, uv in lines:
        # Contrast of the holder strip relative to both surrounding panels.
        z = cv.remap(a, uv, None, cv.INTER_LINEAR).astype("f")
        b = np.median(z, axis=0)
        dark = b[12:17].mean(0)
        pale = (b[:5].mean(0) + b[-5:].mean(0)) * 0.5
        out[name] = (b, pale - dark)
    return out


def window(a, k):
    d = dict(
        wrist=np.s_[77:639, 4:188],
        shoulder_down=np.s_[307:565, 95:1820],
        right=np.s_[78:194, 130:444],
        left=np.s_[80:188, 155:442],
    )
    return a[d[k]]


def lowpass(a, m):
    return cv.resize(a, (m[1], m[0]), interpolation=cv.INTER_AREA)


class Regions:
    def __init__(self, mode, led):
        self.mode = mode
        self.led = led
        self.id = tag = TRAIN[int(led)]
        self.q = q = public(CASES[tag])
        self.source = {}
        self.measure = {}
        self.lines = {}
        self.prior = {}
        self.outline = {}
        for k in C:
            rgb = real(k, ON if led else OFF)
            m = load(tag, k)[0]
            self.source[k] = rgb
            self.lines[k] = list(groups(q, k, m))
            self.measure[k] = specs(rgb, self.lines[k])
            rng = np.random.default_rng(C.index(k) + 77)
            regions = dict(
                base=[5],
                walls=[6],
                center=[11],
                metal=[7],
                robot=[8],
                board=[1, 2, 3],
                room=[0],
                clock=[4],
            )
            out = {}
            for name, ids in regions.items():
                mask = np.isin(m, ids).astype("u1")
                interior = cv.erode(mask, np.ones((4, 4), "u1"))
                coords = np.flatnonzero(interior)
                if len(coords) < 60:
                    continue
                idx = np.unravel_index(
                    rng.choice(coords, min(14000, len(coords)), replace=False), m.shape
                )
                out[name] = idx, rgb[idx].astype("f")
            self.outline[k] = out
            # A mask independent of colour for high frequency residuals.
            from tools.dial_eval import region

            panel = region(tag, k)[1]
            for label, valid in [
                ("rocker", (panel > 0) & (m == 4)),
                ("shell", (panel == 0) & (m == 4)),
            ]:
                loc = np.where(valid)
                if len(loc[0]) > 25:
                    out[label] = (loc, rgb[loc].astype("f"))

    def score(self, frames, save=None):
        rows = {}
        for k in C:
            y = self.source[k]
            fn = convert(self.mode, self.led, k)
            x = fn(frames[k], None)
            if save:
                put(save / (k + ".png"), x)
                put(save / (k + "-raw.png"), frames[k][:, :, :3])
            pred = specs(x, self.lines[k])
            ref = self.measure[k]
            err = {}
            line = []
            for name, (b, c) in pred.items():
                p, q = ref[name]
                line.append([mae(b, p), mae(c, q), np.mean(q), np.mean(c)])
            if line:
                err.update(dict(zip(("strip", "dev", "real", "render"), np.mean(line, axis=0))))
            for key, (idx, a) in self.outline[k].items():
                b = x[idx].astype("f")
                err[key] = mae(b, a)
                if key == "walls":
                    err["spread"] = abs(float(b.std(0).mean() - a.std(0).mean()))
            mask = self.outline[k].get("room")
            if mask:
                idx, z = mask

                def spread(rgb):
                    a = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
                    high = cv.absdiff(a, cv.GaussianBlur(a, (7, 7), 1.4))[idx]
                    return np.r_[high.mean(), np.percentile(high, 90)]

                err["noise"] = float(abs(spread(x) - spread(y)).mean())
            rows[k] = err
        names = set().union(*(set(d) for d in rows.values()))
        means = {key: np.mean([s[key] for s in rows.values() if key in s]) for key in sorted(names)}
        return dict(rows=rows, avg=means)


def objective(p):
    z = p["avg"]
    return (
        0.28 * z["strip"]
        + 0.23 * z["dev"]
        + 0.31 * z["walls"]
        + 0.095 * z["spread"]
        + 0.09 * z["center"]
        + 0.12 * z["base"]
        + 0.06 * z["board"]
        + 0.03 * z["metal"]
    )


def merge(a, b):
    return {k: 0.5 * (a[k] + b[k]) for k in a}


def line(label, score):
    x = score["avg"]
    print(
        label,
        round(objective(score), 3),
        np.round(
            [x[k] for k in ("walls", "strip", "dev", "real", "render", "center", "base", "board")], 1
        ),
        flush=True,
    )


def compare(root, labels):
    for k in C:
        tiles = []
        names = []
        for led in (False, True):
            ref = real(k, ON if led else OFF)
            tiles.append(window(ref, k))
            names.append("on" if led else "off")
            for tag in labels:
                a = img(root / tag / ("on" if led else "off") / (k + ".png"))
                tiles.append(window(a, k))
                names.append(tag)
        m, w, h = {
            "wrist": (len(labels) + 1, 168, 550),
            "shoulder_down": (1, 1118, 173),
            "right": (len(labels) + 1, 450, 169),
            "left": (len(labels) + 1, 450, 169),
        }[k]
        montage(tiles, names, root / (k + ".jpg"), m, h, w)
