"""Impact stress test. Hold the solver clock and initial conditions fixed within each pair."""

from tests.penetration import *
from sorbonne import mj
import xml.etree.ElementTree as ET

real = mj.compile_xml


def change(tau, zeta):
    def xml(cfg, *args, **kw):
        raw, owners = real(cfg, *args, **kw)
        node = ET.fromstring(raw)
        for obj in [*node.findall(".//geom"), *node.findall(".//pair")]:
            if obj.get("priority") == "2":
                continue
            obj.set("solref", str(tau / cfg.physics_hz) + " " + str(zeta))
        return ET.tostring(node, encoding="unicode"), owners

    mj.compile_xml = xml


def test(rate):
    d = RESULT / "penetration" / ("rates-" + str(rate))
    d.mkdir(exist_ok=True, parents=True)
    sites = list(cases())
    # Calibration at the two endpoint velocities. Held tests alter both speed and radius.
    for tau, zeta in [(2.04, 1.0), (2.04, 2.0), (2.04, 4.0), (2.8, 1.0), (2.5, 2.0), (3.0, 2.0)]:
        change(tau, zeta)
        rows = []
        with Env(Config(engine="mujoco", robot=False, cameras=(), physics_hz=rate, hz=rate)) as env:
            for v in (0.38, 2.1):
                a = swept(env, sites, 0.003, v)
                x = np.array([r["final_mm"] for r in a])
                print(
                    "Impact",
                    rate,
                    tau,
                    zeta,
                    v,
                    "min gap",
                    round(min(r["min_gap_mm"] for r in a), 4),
                    "final q",
                    np.round(np.percentile(x, [0, 50, 95, 100]), 3),
                    flush=True,
                )
                rows.extend(a)
        write(d / f"{tau}_{zeta}.json", plain(rows))


if __name__ == "__main__":
    for h in sys.argv[1:]:
        test(int(h))
