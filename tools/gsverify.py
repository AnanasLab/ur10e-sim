"""Run in the existing gsplat image. Full reconstruction audit and independent static room extraction."""

from pathlib import Path
import numpy as np, torch, cv2, json, sys, time
from gsplat import rasterization

root = Path("/archive")
src = root / "outputs/sorbonne-scene-only.4c53qj"
out = Path("/result")


def read(f):
    return json.loads(Path(f).read_text())


def ply(f):
    fields = []
    n = None
    with f.open("rb") as s:
        for line in s:
            w = line.decode().split()
            if w[:1] == ["property"]:
                assert w[1] == "float"
                fields.append((w[-1], "<f4"))
            if w[:2] == ["element", "vertex"]:
                n = int(w[2])
            if w[:1] == ["end_header"]:
                break
        return np.memmap(f, mode="r", dtype=fields, offset=s.tell(), shape=(n,))


def keep_static(xyz, extent, scale, planes):
    def box(lo, hi):
        return ((xyz + extent >= lo) & (xyz - extent <= hi)).all(1)

    remove = (
        box([-0.865, -1.235, -1.15], [0.865, -0.28, 0.14])
        | box([-0.32, -0.33, -1.1], [0.32, 0.32, 0.16])
        | box([-0.58, -1.07, -0.12], [0.58, 0.42, 1.35])
    )
    remove |= box([-0.81, -1.18, 1.06], [0.81, -1.04, 1.22]) | box(
        [-0.15, -1.3, 0.44], [0.15, -0.99, 1.27]
    )
    for x in [-0.73, 0.73]:
        remove |= box([x - 0.07, -1.18, -0.82], [x + 0.07, -1.04, 1.22]) | box(
            [x - 0.18, -1.18, 0.56], [x + 0.18, -0.72, 0.99]
        )
    remove |= box([-0.63, -0.38, -5], [0.63, 0.37, -0.26])
    if not planes:
        remove |= (xyz[:, 2] < -0.802) | (xyz[:, 0] > 0.998) | (xyz[:, 1] > 0.907)
    return ~remove & (np.max(abs(xyz), axis=1) < 9) & (scale.max(1) < 0.45)


def to_gpu(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device="cuda")


def render(attrs, T, K, width, height, depth=True):
    args = dict(sh_degree=3, packed=False, with_ut=True, with_eval3d=True)
    view = to_gpu(np.linalg.inv(T))[None]
    mtx = to_gpu(K)[None]
    col, alpha, _ = rasterization(
        *attrs, view, mtx, width, height, render_mode="RGB+ED" if depth else "RGB", **args
    )
    pix = col[0].cpu().numpy()
    a = alpha[0, :, :, 0].cpu().numpy()
    return pix[:, :, :3], a, pix[:, :, 3] if depth else None


def write(p, im):
    p.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(p), np.uint8(np.clip(im[:, :, ::-1] * 255 + 0.5, 0, 255)))


def verify():
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    s = torch.load(root / "splat_urbase/checkpoint.pt", map_location="cpu", weights_only=True)["splats"]
    xyz = s["means"].numpy()
    print("loaded", torch.cuda.get_device_name(), {k: v.shape for k, v in s.items()})
    raw = ply(root / "splat_urbase/point_cloud.ply")
    small = ply(src / "point_cloud_scene_only.ply")
    keep = np.load(src / "robot-mask.npz")["keep"]
    assert len(keep) == len(xyz) == len(raw) == 3000000
    assert len(small) == keep.sum()
    for i, k in enumerate("xyz"):
        assert np.array_equal(xyz[:, i], raw[k])
        assert np.array_equal(xyz[keep, i], small[k])
    print("exact verified", len(xyz), int(keep.sum()))
    sig = s["scales"].exp()
    o = s["opacities"].sigmoid().reshape(-1)
    base = [s["means"], s["quats"], sig, o, torch.cat([s["sh0"], s["shN"]], dim=1)]

    def select(mask=None):
        return [t.cuda() if mask is None else t[mask].cuda().contiguous() for t in base]

    f = read(root / "frameset_urbase/frameset.json")["frames"]
    split = read(root / "splat_urbase/split.json")
    rig = read("/project/artifacts/rig.json")["cameras"]
    folds = read("/project/results/folded/frames.json")
    stats = {"fields": {k: list(v.shape) for k, v in s.items()}, "masks": {}, "views": []}
    variance = sig.numpy()
    static = (
        keep_static(xyz, np.minimum(0.12, 2 * variance.max(1, keepdims=True)), variance, True)
        & keep
        & (o.numpy() > 0.045)
    )
    residual = (
        keep_static(xyz, np.minimum(0.12, 2 * variance.max(1, keepdims=True)), variance, False)
        & keep
        & (o.numpy() > 0.045)
    )
    for group, mask in [("full", None), ("scene", keep), ("cleared", static), ("residual", residual)]:
        attrs = select(mask)
        stats["masks"][group] = int(attrs[0].shape[0])
        print(group, stats["masks"][group])
        # Exact projection, prior to lens remapping. These pixels never enter the 8x8 fitter.
        for k, r in rig.items():
            w, h = r["size"]
            T = np.array(r["T_reference"])
            pix, a, d = render(attrs, T, r["K"], w, h)
            write(out / group / (k + ".png"), pix)
            np.savez(out / group / (k + ".npz"), alpha=a.astype("f"), depth=d.astype("f"))
        if group in ("full", "scene"):
            for i, r in enumerate(f):
                if r["name"] not in split["holdout"]:
                    continue
                img = cv2.imread(str(root / "frameset_urbase" / r["name"]))[:, :, ::-1]
                T = np.linalg.inv(r["world_to_camera"])
                K = r["intrinsics"]
                pix, a, d = render(attrs, T, K, r["width"], r["height"])
                residuals = img.astype("f") - np.clip(pix, 0.0, 1.0) * 255.0
                DA = np.load(root / "frameset_urbase" / r["depth"])
                C = np.load(root / "frameset_urbase" / r["confidence"])
                V = (DA > 0.1) & (C >= 2) & (cv2.resize(a, DA.shape[::-1]) > 0.75)
                DE = abs(DA - cv2.resize(d, DA.shape[::-1]))

                def med(mask):
                    return float(np.median(DE[mask]) * 1000.0) if np.any(mask) else None

                scores = dict(
                    group=group,
                    name=r["name"],
                    mode=r["mode"],
                    mae=float(np.abs(residuals).mean()),
                    psnr=float(10 * np.log10(255**2 / np.mean(residuals**2))),
                    valid=int(V.sum()),
                    depth_med_mm=med(V),
                    alpha=float(a.mean()),
                )
                stats["views"].append(scores)
                if i % 7 == 0:
                    write(
                        out / group / Path(r["name"]).name,
                        cv2.resize(pix, (640, 480), interpolation=cv2.INTER_AREA),
                    )
            print("held", len([r for r in stats["views"] if r["group"] == group]))
        else:
            for i in [0, 24, 65, 112, 180, 245]:
                r = folds["rig"]
                T = np.array(folds["rows"][i]["camera"])
                pix, a, d = render(attrs, T, r["K"], *r["size"])
                write(out / group / f"folded-{i}.png", pix)
            np.save(out / (group + ".npy"), mask)
        (out / "scores.json").write_text(json.dumps(stats, indent=2))
        del attrs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode():
        verify()
