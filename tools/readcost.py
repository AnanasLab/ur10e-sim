"""Time individual Isaac USD pose and PhysX contact operations, preserving values."""

from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "multi_gpu": False,
        "disable_viewport_updates": True,
        "enable_crashreporter": False,
    }
)
from sorbonne.physx import *
from pxr import Sdf
from time import perf_counter as clock
import cProfile, pstats, io, traceback

D = RESULT / "step-cost"
D.mkdir(exist_ok=True, parents=True)


def main(e):
    opts = read(RESULT / "cases/003656/case.json")["placement"]
    e.reset(objects(e.cfg, opts), last(fk(Q0, 0)))
    for i in range(5):
        state = e.advance(16, None)
    a, b = e.sim.get_contact_report()[:2]
    print(
        "types",
        [(type(q).__name__, repr(q)[:100]) for q in (a, b, a[0].collider0, b[0], b[0].position)],
        flush=True,
    )
    print("fields", dir(b[0].position), flush=True)
    result = {}
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(60):
        state = e.state()
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).strip_dirs().sort_stats("tottime").print_stats(28)
    print("detailed costs", s.getvalue())

    def test(name, fun, count=50):
        try:
            fun()
            arr = []
            for _ in range(count):
                t = clock()
                val = fun()
                arr.append((clock() - t) * 1e3)
            z = result[name] = [round(v, 5) for v in np.percentile(arr, [5, 50, 95])]
            print("cost", name, z, flush=True)
        except Exception as exc:
            print("unsupported", name, repr(exc)[:155])

    test("state", e.state)
    test("get_contact_report", e.sim.get_contact_report)
    test("path", lambda: [str(PhysicsSchemaTools.intToSdfPath(h.collider0)).split("/")[3] for h in a])
    test("copy_pos_list", lambda: [np.array(list(d.position)) for d in b])
    test("copy_pos_array", lambda: [np.array(d.position) for d in b])

    def vec(x):
        return np.array([x[0], x[1], x[2]])

    def vec2(x):
        return np.array([x.x, x.y, x.z])

    test("direct", lambda: [vec(d.position) for d in b])
    test("direct_xyz", lambda: [vec2(d.position) for d in b])
    test("vec_access", lambda: [d.position for d in b])
    test("one", lambda: [d.position[0] for d in b])
    test("dot_list", lambda: [np.dot(list(d.impulse), list(d.normal)) for d in b])
    test("dot_vec", lambda: [np.dot(vec(d.impulse), vec(d.normal)) for d in b])

    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    test("dot_direct", lambda: [dot(d.impulse, d.normal) for d in b])
    test(
        "transforms",
        lambda: [
            np.asarray(node.GetLocalTransformation()).T.copy() for node, body, com in e.dyn.values()
        ],
    )
    test(
        "get_ang",
        lambda: [
            np.deg2rad(np.array(body.GetAngularVelocityAttr().Get(), float))
            for node, body, com in e.dyn.values()
        ],
    )
    test(
        "get_vel",
        lambda: [np.array(body.GetVelocityAttr().Get(), float) for node, body, com in e.dyn.values()],
    )
    test("cross", lambda: [np.r_[com - np.cross(com, com), com] for node, body, com in e.dyn.values()])
    test("events", lambda: [(d.separation, d.normal, d.impulse, d.position) for d in b])
    write(D / "read.json", result)


e = Physics(Config(engine="isaac", quality="off", chess=True))
try:
    main(e)
finally:
    e.close()
    app.close(wait_for_replicator=False)
