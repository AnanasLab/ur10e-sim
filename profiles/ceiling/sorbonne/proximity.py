"""Read-only finite-mesh distance queries for scripted robot vs fixed stand.
An explicit MuJoCo collision query also works with PhysX poses. This is separate
from both solvers' dynamic contact reports. It never advances or moves the scene.
"""

from .mj import mj, compile_xml
from .model import *


class StandProbe:
    def __init__(self):
        cfg = Config(engine="mujoco", robot=True)
        xml, owners = compile_xml(cfg, {}, last(fk(Q0, 0)))
        self.model = m = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(m)
        self.names = [owners[m.geom(i).name] for i in range(m.ngeom)]
        self.parts = np.flatnonzero([k in STAND for k in self.names])
        self.arm = np.flatnonzero([k not in STAND for k in self.names])
        self.keys = [m.body(i).name for i in range(m.nbody) if m.body_mocapid[i] >= 0]
        self.ids = [m.body(k).mocapid[0] for k in self.keys]

    def query(self, links, range_m):
        if not np.isfinite(range_m) or not 0 <= range_m <= 2:
            raise ValueError("Expected range_m in [0,2] m")
        m = self.model
        d = self.data
        x = np.stack([links[k] for k in self.keys])
        d.mocap_pos[self.ids] = x[:, :3, 3]
        d.mocap_quat[self.ids] = np.roll(R.from_matrix(x[:, :3, :3]).as_quat(), 1, axis=1)
        mj.mj_forward(m, d)
        M = d.geom_xmat.reshape(-1, 3, 3)
        center = d.geom_xpos + np.einsum("ijk,ik->ij", M, m.geom_aabb[:, :3])
        radius = np.einsum("ijk,ik->ij", np.abs(M), m.geom_aabb[:, 3:])
        a, b = self.arm[:, None], self.parts[None, :]
        lo = np.max(np.abs(center[a] - center[b]) - radius[a] - radius[b], axis=-1)
        ii, jj = np.nonzero(lo <= range_m + 1.0e-6)
        results = {}
        pair = np.empty(6)
        for i, j in zip(self.arm[ii], self.parts[jj]):
            key = (self.names[i], self.names[j])
            value = mj.mj_geomDistance(m, d, int(i), int(j), range_m + 1e-5, pair)
            if value > range_m or (key in results and results[key]["separation"] <= value):
                continue
            results[key] = dict(
                link=key[0],
                part=key[1],
                separation=float(value),
                on_link=pair[:3].copy(),
                on_stand=pair[3:].copy(),
            )
        return sorted(results.values(), key=lambda x: x["separation"])
