"""Area integrals for rear supports and side emitters on four panels."""

from tools.surfaces import *
from sorbonne.shields import coordinates, KEYS, MATERIALS
import re

ROOT_FIELDS = ART / "shields"
W, H = 1152, 192


@lru_cache(None)
def supports():
    q = np.array(TABLE["Q"])
    data = []
    for r in props():
        m = re.fullmatch("holder_(near|far|robot|outside)_([0-9]+)", Path(r["path"]).name)
        if not m:
            continue
        side = m.group(1)
        j = KEYS.index(side)
        xyz = r["data"][:, :3]
        local = (xyz - np.array(TABLE["center"])) @ q
        t, u, n, d = frame(side)
        a = xyz @ n
        a0 = local[:, int(j < 2)]
        depth = d - a.max()
        data.append(
            dict(
                key=m.group(0),
                j=j,
                depth=depth,
                left=a0.min(),
                right=a0.max(),
                z0=local[:, 2].min(),
                z1=local[:, 2].max(),
            )
        )
    return data


def factor(x, u, v, h):
    # Cosine-weighted solid angle subtended by an infinitely long strip at depth h.
    # Limit its extent on the other axis via a second strip.
    a = x - u
    b = x - v
    return 0.5 * (a / np.sqrt(a * a + h * h) - b / np.sqrt(b * b + h * h))


@lru_cache(None)
def fields(blur):
    Q = np.array(TABLE["Q"])
    center = np.array(TABLE["center"])
    profiles = []
    emitters = []
    cavities = []
    for j, key in enumerate(KEYS):
        v, x = np.indices((H, W), dtype="f")
        x = ((x + 0.5) / W - 0.5) * (0.735 if j < 2 else 1.47)
        z = (1.0 - (v + 0.5) / H) * 0.256 - 0.025
        visibility = np.ones_like(x)
        for r in supports():
            if j != r["j"]:
                continue
            depth = max(0.001, blur * r["depth"])
            visibility *= 1.0 - factor(x, r["left"], r["right"], depth) * factor(
                z, r["z0"], r["z1"], depth
            )
        profiles.append(1.0 - visibility)
        cavities.append(np.exp(-abs(z) / 0.024))
        t, u, n, d = frame(key)
        local = np.zeros((H, W, 3), "f")
        local[:, :, int(j < 2)] = x
        local[:, :, 2] = z
        P = local @ Q.T + center
        along = Q[:, int(j >= 2)]
        P += np.expand_dims((d - P @ n) / (along @ n), -1) * along
        err = coordinates(P, key)
        assert np.max(abs(err[:, :, 1] - (0.25 * (j + 1.0 - (v + 0.5) / H)))) < 1.0e-5
        lit = np.zeros(x.shape)
        for i, pt in enumerate(light()["ledPoints"]):
            c = np.array(pt[:3])
            axis = np.array([1.0, 0, 0] if not i else [0.0, 0.0, 1.0])
            d = (P - c) @ axis
            delta = c + np.clip(d, -0.5 * pt[3], 0.5 * pt[3])[:, :, None] * axis - P
            R = np.linalg.norm(delta, axis=2)
            along = delta / (R[:, :, None] + 0.0001)
            emitter = np.array([0.0, 0.0, -1.0] if i == 0 else [1.0 if i == 1 else -1.0, 0.0, 0.0])
            reach = 0.11 + 0.89 * np.maximum(0.0, -along @ emitter)
            # Finite width protects against a nonphysical divergence at the rail.
            lit += reach * (0.42 + 0.58 * abs(along @ n)) * 0.012 / (0.004 + R**2)
        emitters.append(lit)
    return [np.vstack(v[::-1]) for v in (profiles, cavities, emitters)]


def srgb(a):
    x = np.clip(a, 0.0, 1.0)
    return np.uint8(
        np.rint(255 * np.where(x < 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055))
    )


def bands(short, frost):
    return np.repeat(np.array([frost, short]), 2 * H, axis=0).reshape(4 * H, 1, 3)


def build(blur=1.0, gain=0.5, cavity=0.13, shift=1.0, tag="selected", diffuse=None):
    ROOT_FIELDS.mkdir(exist_ok=True, parents=True)
    mask, ao, lamp = fields(blur)
    exposure = (1.0 - gain * mask) * (1.0 - cavity * ao)
    l = diffuse or light()
    rgb = bands(l["short"], l["wall"]) * shift
    tex = srgb(exposure[:, :, None] * rgb)
    glow = srgb(lamp[:, :, None] * np.array([0.88, 0.94, 1.0]) * exposure[:, :, None])
    put(ROOT_FIELDS / (tag + ".png"), tex)
    put(ROOT_FIELDS / (tag + "-light.png"), glow)
    return dict(
        diffuse_reflection_color=tag + ".png",
        specular_transmission_color=tag + ".png",
        emission_color=tag + "-light.png",
    )


if __name__ == "__main__":
    build()
    write(ROOT_FIELDS / "geometry.json", plain(supports()))
    print("supports", len(supports()))
