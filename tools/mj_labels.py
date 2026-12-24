"""Identify the actual rendered meshes responsible for missing or discoloured pixels."""

from tools.mj_materials import *
from sorbonne.native import mj
from collections import Counter
import os, json

D = RESULT / "fit" / "mj-visibility"


def run(led):
    dst = D / ("on" if led else "off")
    dst.mkdir(parents=True, exist_ok=True)
    job = Pass(led)
    R = job.r
    q = job.fit.q
    try:
        # Draw once without changing the model or the physics.
        first, _ = R.capture(q["links"], q["cams"], q["specs"])
        for flag in (mj.mjtRndFlag.mjRND_SEGMENT, mj.mjtRndFlag.mjRND_IDCOLOR):
            R.scn.flags[flag] = True
        encoded, _ = R.capture(q["links"], q["cams"], q["specs"])
        scn = R.scn
        labels = {}
        for i in range(scn.ngeom):
            v = scn.geoms[i]
            j = v.segid + 1
            if j < 1 or v.objtype != mj.mjtObj.mjOBJ_GEOM:
                continue
            g = R.m.geom(v.objid)
            labels[j] = dict(
                id=v.objid,
                material=R.m.material(int(g.matid[0])).name.split("__")[-1],
                name=g.name,
                body=R.m.body(int(g.bodyid[0])).name,
            )
        write(dst / "names.json", plain(labels))
        for flag in (mj.mjtRndFlag.mjRND_SEGMENT, mj.mjtRndFlag.mjRND_IDCOLOR):
            R.scn.flags[flag] = False
        pristine = R.m.geom_group.copy()
        for i in range(R.m.ngeom):
            if "Baked_view_" in R.m.geom(i).name:
                R.m.geom_group[i] = 5
        R.opt.geomgroup[5] = 0
        base, _ = R.capture(q["links"], q["cams"], q["specs"])
        R.m.geom_group[:] = pristine
        table = {}
        for k, rgb in first.items():
            f = convert("mj", led, k)
            name = encoded[k].astype("i") @ np.array([1, 256, 65536])
            xy = warp(k).xy
            if xy.size:
                name = cv.remap(name.astype("f"), xy, None, cv.INTER_NEAREST).astype(int)
            np.save(dst / (k + "-ids.npy"), name.astype("u2"))
            a = f(rgb, None)
            t = job.fit.source[k]
            bg = f(base[k], None)
            put(dst / (k + ".png"), a)
            put(dst / (k + "-base.png"), bg)
            tags = {}
            colors = np.zeros((max(labels) + 1, 3), "u1")
            for j, count in Counter(name.ravel()).most_common():
                if count < 30:
                    continue
                label = labels.get(int(j), dict(name="sky", material="sky"))["material"]
                mask = name == j
                b, v, u = a[mask].astype("f"), t[mask].astype("f"), bg[mask].astype("f")
                colors[j] = np.random.default_rng(j).integers(50, 255, 3)
                tags[str(j)] = dict(
                    mesh=label,
                    n=count,
                    mae=abs(b - v).mean(),
                    blank=abs(u - v).mean(),
                    real=v.mean(0),
                    pred=b.mean(0),
                    bias=np.median(b - v, 0),
                    flatness=np.std(b, 0),
                )
            table[k] = tags
            put(dst / (k + "-ids.png"), colors[name])
            print(k, "main labels", [(j, z["mesh"][:32], z["n"]) for j, z in list(tags.items())[:7]])
            if k in ("left", "right"):
                montage(
                    [t, a, bg, colors[name]],
                    ["real", "native", "without residual", "IDs"],
                    dst / (k + ".jpg"),
                    2,
                    480,
                    640,
                )
        write(dst / "table.json", plain(table))
    finally:
        job.close()


if __name__ == "__main__":
    run(True)
    run(False)
