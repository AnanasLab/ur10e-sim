"""Small rotations of freely falling blocks. No impulses, no angular velocities."""

from sorbonne import *
from sorbonne.paths import RESULT, write
from scipy.spatial.transform import Rotation
import numpy as np
import sys


def verify(engine, name):
    angles = [
        0.0,
        0.00005,
        0.00013,
        0.00025,
        0.00047,
        0.0009,
        0.0015,
        0.003,
        0.008,
        0.01985,
        0.03,
        0.063,
        0.21,
        1.10,
        3.1414,
    ]
    poses = []
    for j, a in enumerate(angles):
        off = np.array([0.18 * ((j % 5) - 2), 0.135 * ((j // 5) - 1), 0.26])
        axis = np.array([-0.956, 0.27, 0.11])
        axis /= np.linalg.norm(axis)
        poses.append(mat(at_table(*off), Rotation.from_rotvec(axis * a).as_quat()))
    objs = [block(f"ballast{j}", pose=t) for j, t in enumerate(poses)]
    poses.append(table_pose(0.45, 0.0, 0.32))
    objs.append(block("tableframe", pose=poses[-1]))
    with Env(Config(engine=engine, robot=False, cameras=(), hz=240, objects=tuple(objs))) as e:
        o, i = e.reset()
        results = []
        initial = np.array(poses)[:, :3, :3]
        for j in range(13):
            assert not i["contacts"]
            actual = np.stack([i["objects"][x["name"]]["pose"][:3, :3] for x in objs])
            diff = Rotation.from_matrix(initial.transpose(0, 2, 1) @ actual).magnitude() * 1.0e6
            results.append(diff.tolist())
            if j in (0, 1, 12):
                print(engine, j, "microrad", diff.round(2), flush=True)
            if j < 12:
                o, _, _, _, i = e.step()
        worst = float(np.max(results))
        write(
            RESULT / ("angles-" + name + "-" + engine + ".json"),
            dict(rad=angles, errors_urad=results, worst=worst),
        )
        print("max urad", worst)
        return worst


if __name__ == "__main__":
    peak = verify(
        sys.argv[1] if len(sys.argv) > 1 else "isaac", sys.argv[2] if len(sys.argv) > 2 else "final"
    )
    if len(sys.argv) < 3:
        assert peak < 2.0
