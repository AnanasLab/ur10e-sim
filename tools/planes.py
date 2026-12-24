"""Reproduce the fixed-shape cooking experiment on the same vertices as both solvers."""

from tools.physics_variants import *


def variant(name):
    d = setup("geom_" + name)
    path = d / "sorbonne" / "physx.py"
    s = path.read_text()
    hook = """
        base=path.startswith('/World/Stand/working_surface/')
        kind='convexHull'
        if base:
            print('SCHEMA',X.PhysxConvexHullCollisionAPI.GetSchemaAttributeNames(),flush=True)
            v=np.array(g['vertices'])
            A=table_pose()
            v=(v-A[:3,3])@A[:3,:3]
            if APPLY_LOCAL:
                g=dict(g,vertices=v.tolist(),p=A[:3,3],q=xyzquat(A)[3:])
            if AS_PRISM:
                # Geometric sensitivity control. Keep the two outermost parallel faces.
                from scipy.spatial import ConvexHull
                f=v[v[:,2]>-.00001,:2]
                f=f[ConvexHull(f).vertices]
                vs=np.vstack([np.column_stack([f,np.full(len(f),z)])for z in [0.,-.007]])
                g=dict(g,vertices=vs.tolist(),faces=ConvexHull(vs).simplices.tolist(),p=A[:3,3],q=xyzquat(A)[3:])
            if USE_MESH:kind='none'
"""
    for key, present in [
        ("APPLY_LOCAL", "local" in name),
        ("AS_PRISM", "prism" in name),
        ("USE_MESH", "triangle" in name),
    ]:
        hook = hook.replace(key, str(present))
    s = s.replace("        if t=='mesh':", hook + "\n        if t=='mesh':", 1).replace(
        "CreateApproximationAttr('convexHull')", "CreateApproximationAttr(kind)"
    )
    path.write_text(s)
    execute(d, ["tests.support", "isaac", name])


if __name__ == "__main__":
    for name in sys.argv[1:]:
        variant(name)
