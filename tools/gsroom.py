"""Bake only static room geometry from checkpoint tensors. Exclude robot and apparatus first."""

from gsverify import *


def prior():
    s = torch.load(root / "splat_urbase/checkpoint.pt", map_location="cpu", weights_only=True)["splats"]
    xyz = s["means"].numpy()
    keep = np.load(src / "robot-mask.npz")["keep"]
    sig = s["scales"].exp()
    o = s["opacities"].sigmoid().reshape(-1)
    scale = sig.numpy()
    # Discard Gaussians whose support straddles the workcell.
    extent = np.minimum(0.128, 2.4 * scale.max(1, keepdims=True))

    def box(lo, hi):
        return ((xyz + extent >= lo) & (xyz - extent <= hi)).all(1)

    remove = box([-0.795, -1.185, -1.12], [0.795, -0.326, 0.115]) | box(
        [-0.355, -0.4, -1.2], [0.355, 0.345, 0.19]
    )
    remove |= box([-0.74, -1.18, 1.04], [0.74, -1.038, 1.23]) | box(
        [-0.18, -1.31, 0.45], [0.18, -0.99, 1.27]
    )
    for x in [-0.73, 0.73]:
        remove |= box([x - 0.084, -1.2, -0.89], [x + 0.084, -1.035, 1.245]) | box(
            [x - 0.164, -1.22, 0.55], [x + 0.164, -0.75, 0.97]
        )
    # Stand and its overhead harness. Keep the computer on the far side.
    remove |= box([-0.63, -0.38, -5], [0.63, 0.37, -0.25]) | box(
        [-0.60, -1.066, -0.15], [0.60, 0.36, 1.26]
    )
    # The rear display is outside the workcell. Its frontmost surface is 65 mm behind the long guard.
    x, y, z = xyz.T
    display = (
        (x > -0.685)
        & (x < -0.106)
        & (y > -1.245)
        & (y < -1.153)
        & (z > -0.139)
        & (z < 0.22)
        & (scale.max(1) < 0.036)
    )
    remove &= ~display
    keep = (
        keep
        & (~remove)
        & (o.numpy() > 0.035)
        & (np.max(abs(xyz), axis=1) < 8.6)
        & (scale.max(1) < 0.38)
    )
    return [
        t[keep].cuda().contiguous()
        for t in (s["means"], s["quats"], sig, o, torch.cat([s["sh0"], s["shN"]], dim=1))
    ], keep


def orientation(z, up):
    z = np.array(z, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def scene():
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    a, mask = prior()
    print("room", int(mask.sum()))
    np.save(out / "room.npy", mask)
    rig = read("/project/artifacts/rig.json")["cameras"]
    poses = {}
    for k, r in rig.items():
        w, h = r["size"]
        T = np.array(r["T_reference"])
        poses[k] = [w, h, T, r["K"]]
    for name, p in [
        ("origin", [0.0, -0.75, 0.45]),
        ("positive", [0.70, -0.83, 0.575]),
        ("negative", [-0.70, -0.83, 0.575]),
        ("robot", [0.0, -0.06, 0.58]),
    ]:
        for tag, z in [
            ("x+", [1, 0, 0]),
            ("x-", [-1, 0, 0]),
            ("y+", [0, 1, 0]),
            ("y-", [0, -1, 0]),
            ("z+", [0, 0, 1]),
            ("z-", [0, 0, -1]),
        ]:
            u = [0, 0, 1] if z[2] == 0 else [0, 1, 0]
            t = np.eye(4)
            t[:3, :3] = orientation(z, u)
            t[:3, 3] = p
            size = 1280
            f = size * 0.478
            poses[name + "_" + tag] = [
                size,
                size,
                t,
                [[f, 0, size * 0.5 - 0.5], [0, f, size * 0.5 - 0.5], [0, 0, 1]],
            ]
    d = out / "probe"
    d.mkdir(exist_ok=True)
    for k, (w, h, T, K) in poses.items():
        pix, m, z = render(a, T, K, w, h)
        # Exact linear premultiplied tensor values, scale 0..1. No content behind the void.
        write(d / (k + ".png"), pix)
        np.savez(d / (k + ".npz"), alpha=m.astype("f"), depth=z.astype("f"), K=K, T=T)
        print(
            k, float(m.mean()), np.percentile(z[m > 0.7], [20, 50, 80]) if np.sum(m > 0.7) > 1 else "-"
        )


if __name__ == "__main__":
    with torch.inference_mode():
        scene()
