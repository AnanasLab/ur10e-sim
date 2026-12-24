"""Static board drift and contact report after long pauses. Public API only."""

from sorbonne import *
from sorbonne.paths import ART, RESULT, read, write
from scipy.spatial.transform import Rotation
from time import perf_counter as clock
from pathlib import Path
import numpy as np, sys


def verify(engine, name, seconds=90, hz=3, layout="record", robot=False):
    initial = read(ART / "replay.json")["initial"] if layout != "default" else {}
    if layout == "few":
        initial["pieces"] = {
            k: x for k, x in initial["pieces"].items() if k in ["a7", "c7", "h2", "g2", "b7"]
        }
    out = RESULT / "rest"
    out.mkdir(exist_ok=True)
    tag = (
        engine
        + "-"
        + name
        + "-"
        + layout
        + "-"
        + str(seconds)
        + "-"
        + str(hz)
        + ("-robot" if robot else "")
    )
    log = out / (tag + ".json")
    if log.exists():
        return read(log)
    t0 = clock()
    with Env(Config(engine=engine, robot=robot, chess=True, cameras=(), hz=hz)) as e:
        o, i = e.reset(options=initial)
        names = [k for k in sorted(i["objects"]) if k.startswith("piece_")]
        frames = []
        contacts = []
        v = []
        active = []
        for j in range((seconds + 4) * hz):
            o, _, _, _, i = e.step()
            if j < 4 * hz - 1:
                continue
            frames.append(np.stack([i["objects"][k]["pose"] for k in names]))
            v.append(np.stack([i["objects"][k]["velocity"] for k in names]))
            contacts.append(len(i["contacts"]))
            active.append(
                len(set(c[k] for c in i["contacts"] for k in ("a", "b") if c[k].startswith("piece_")))
            )
        q = np.array(frames)
        vel = np.array(v)
        delta = (q[:, :, :3, 3] - q[0, :, :3, 3]) * 1000
        err = np.linalg.norm(delta, axis=2)
        degree = np.rad2deg(
            Rotation.from_matrix(
                (q[:, :, :3, :3] @ q[0, :, :3, :3].transpose(0, 2, 1)).reshape(-1, 3, 3)
            )
            .magnitude()
            .reshape(err.shape)
        )
        datum = dict(
            name=name,
            engine=engine,
            hz=hz,
            seconds=seconds,
            layout=layout,
            robot=robot,
            warm=4,
            wall_s=clock() - t0,
            contacts=[min(contacts), max(contacts)],
            supported=[min(active), max(active)],
            max_mm=float(np.max(err)),
            max_angle_deg=float(np.max(degree)),
            names=names,
            stats={
                k: dict(
                    delta_mm=delta[-1, u].tolist(),
                    drift_mm=float(err[:, u].max()),
                    rotation_deg=float(degree[:, u].max()),
                    lin_max_mm_s=float(np.linalg.norm(vel[:, u, :3], axis=1).max() * 1000),
                    ang_max_rad_s=float(np.linalg.norm(vel[:, u, 3:], axis=1).max()),
                )
                for u, k in enumerate(names)
            },
        )
        print(
            tag,
            round(datum["wall_s"], 2),
            "s",
            "drift",
            round(datum["max_mm"], 6),
            "rot",
            round(datum["max_angle_deg"], 4),
            "contacts",
            datum["contacts"],
            "support",
            datum["supported"],
            flush=True,
        )
        np.savez_compressed(
            out / (tag + ".npz"), delta=delta, degree=degree, velocity=vel, contacts=contacts
        )
        write(log, datum)
        return datum


if __name__ == "__main__":
    verify(
        sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], "--robot" in sys.argv
    )
