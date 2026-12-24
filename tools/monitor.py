"""Close the rear display surface using the original 3D survey, including its relief.

Colour is the training-scan radiance in the camera-facing direction, not a
photograph of a game. The monitor is behind the outside edge of the workcell.
"""

from tools.capture_room import *
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator


def panel(root):
    # Bounds are estimated in the robot frame from the below set of surfels.
    m = np.load(ART / "surround" / "gaussian.npz")
    x, y, z = m["xyz"].T
    v = (
        coarse(m["xyz"])
        & (z > -0.096)
        & (z < 0.208)
        & (m["opacity"] > 0.15)
        & (m["scale"].max(1) < 0.03)
    )
    v &= (y > -1.247) & (y < -1.15)
    xx = x[v]
    yy = y[v]
    zz = z[v]
    # Fit the low curvature section robustly, retaining local median residuals.
    keep = np.ones(len(xx), bool)

    def basis(x, z):
        return np.stack((x, x * x, z, x * z, z * z, np.ones_like(z)), axis=-1)

    A = basis(xx, zz)
    for it in range(4):
        model = np.linalg.lstsq(A[keep], yy[keep], rcond=None)[0]
        res = yy - A @ model
        keep = abs(res) < 0.023
    bounds = np.percentile(xx[keep], [1.0, 99.0])
    top = np.percentile(zz[keep], 98.9)
    bottom = -0.097
    stats = dict(
        bounds=bounds,
        top=top,
        bottom=bottom,
        source=len(A),
        fit=keep.sum(),
        model=model,
        mad=np.median(abs(res[keep])),
    )
    w, h = 76, 42
    u = np.linspace(bounds[0], bounds[1], w)
    a = np.linspace(bottom, top, h)
    U, B = np.meshgrid(u, a)
    c = np.column_stack(
        ((zz - bottom) / (top - bottom) * (h - 1), (xx - u[0]) / (u[-1] - u[0]) * (w - 1))
    )
    c = np.rint(c[keep]).astype("i")
    c[:, 1] = c[:, 1].clip(0, w - 1)
    c[:, 0] = c[:, 0].clip(0, h - 1)
    num = np.zeros(U.shape)
    den = np.zeros(U.shape)
    np.add.at(num, (c[:, 0], c[:, 1]), res[keep])
    np.add.at(den, (c[:, 0], c[:, 1]), 1.0)
    relief = gaussian_filter(num, 1.77) / (gaussian_filter(den, 1.77) + 0.12)
    Y = gaussian_filter((basis(U, B) @ model + relief).clip(-1.232, -1.166), 1.25)
    P = np.dstack((U, Y, B))
    s = np.arange(h * w).reshape(h, w)
    i, j, k, l = s[:-1, :-1], s[1:, :-1], s[1:, 1:], s[:-1, 1:]
    f = np.stack([i, j, k, i, k, l], -1).reshape(-1, 3)
    v = P.reshape(-1, 3)[f]
    normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    print(
        "depth/mm",
        np.round(np.percentile(Y, [0, 50, 100]) * 1000, 1),
        "normal",
        np.round(np.percentile(normal[:, 1], [0, 50, 100]), 3),
        flush=True,
    )
    assert np.min(normal[:, 1]) > 0.85
    # Crop the measured SH3 texture on the fitted convex casing.
    im, Z, ok, T, K = original("shoulder_down")
    uv = (P - T[:3, 3]) @ T[:3, :3] @ K.T
    uv = uv[:, :, :2] / uv[:, :, 2:]
    H, W = im.shape[:2]
    pts = (uv + 0.5) / np.array([W, H])
    pts[:, :, 1] = 1.0 - pts[:, :, 1]
    d = np.concatenate((v, np.repeat(normal[:, None, :], 3, 1), pts.reshape(-1, 2)[f]), -1).reshape(
        -1, 8
    )
    file = root / "view_display.png"
    put(file, im)
    stats.update(y=[Y.min(), Y.max()], coverage=ok[np.int32(uv[:, :, 1]), np.int32(uv[:, :, 0])].mean())
    write(root / "display.json", plain(stats))
    return dict(
        data=d.astype("f"),
        path="/World/StaticRoom/view_display",
        owner="",
        material="Baked_view_display",
        diffuse=[1.0, 1.0, 1.0],
        rough=1.0,
        metal=0.0,
        tex=str(file),
    )


def fixture(x):
    return (
        (x[..., 0] > -0.707)
        & (x[..., 0] < -0.125)
        & (x[..., 1] > -1.42)
        & (x[..., 1] < -1.111)
        & (x[..., 2] > -0.146)
        & (x[..., 2] < 0.252)
    )


def generate(tag):
    root = D / tag
    root.mkdir(exist_ok=True, parents=True)
    room.RS = root
    room.view = original
    room.occluded = reconcile
    meshes = [panel(root)]
    tests = []
    # Remove fragments which duplicate the reconstructed casing. Use the
    # side-view depth to disambiguate chair legs and objects across the room.
    pitch = int(tag.split("-")[1])
    order = (
        ["left", "right", "shoulder_down"]
        if "alternate" not in tag
        else ["shoulder_down", "right", "left"]
    )
    for name in order + ["origin_x-", "origin_y-", "origin_x+", "origin_y+"]:
        aux = name.startswith("origin")
        m = room.triangles(
            name,
            11 if aux else (pitch * 2 if name == "shoulder_down" else pitch),
            tests,
            0.15 if "loose" in tag else 0.082,
        )
        a = m["data"].reshape(-1, 3, 8)
        keep = ~fixture(a[:, :, :3]).any(1)
        if "normal" in tag:
            # Approximate diffuse lighting with gravity-aligned microfacets
            # when the actual radiance already comes from a 3DGS field.
            a[:, :, 3:6] = [0.0, 0.0, 1.0]
        if aux and "few" in tag:
            p = a[:, :, :3].mean(1)
            keep &= ((p[:, 2] > 0.14) & (p[:, 1] < -1.17)) | ((p[:, 0] > -0.16) & (p[:, 0] < 0.16))
        if keep.any():
            meshes.append(dict(m, data=a[keep].reshape(-1, 8)))
    stats = {v["material"]: len(v["data"]) // 3 for v in meshes}
    with (root / "proxy.pkl").open("wb") as f:
        pickle.dump(meshes, f, protocol=5)
    write(root / "mesh.json", stats)
    print(tag, sum(stats.values()), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        generate(tag)
