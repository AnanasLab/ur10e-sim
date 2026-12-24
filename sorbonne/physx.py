"""Private CPU PhysX stage inside Isaac Sim 6.2. Explicit fixed simulation clock."""

from pxr import (
    Usd,
    UsdGeom,
    UsdPhysics as P,
    PhysxSchema as X,
    UsdUtils,
    Gf,
    Vt,
    PhysicsSchemaTools,
    UsdShade,
    Sdf,
)
import omni.physx
from .model import *


def xf(t):
    return Gf.Matrix4d(*np.asarray(t, dtype=float).T.ravel().tolist())


def write_pose(prim, t):
    node = UsdGeom.Xformable(prim)
    tr = node.AddTranslateOp()
    q = node.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    v = xyzquat(t)
    tr.Set(Gf.Vec3d(*v[:3].tolist()))
    q.Set(Gf.Quatd(float(v[6]), *v[3:6].tolist()))
    return tr, q


def plate_frame(key, g):
    """Condition a thin hull before cooking. Every authored point maps back to itself."""
    v = np.asarray(g["vertices"])
    normal = 2 if key == "working_surface" else 0
    axes = table_pose()[:3, :3]
    if normal == 0:
        tilt = np.arcsin(1 / 6) * (1 if key == "guard_far" else -1)
        axes = axes @ R.from_euler("y", tilt).as_matrix()
    centre = v.mean(axis=0)
    stretch = np.ones(3)
    stretch[normal] = 16.0
    w = (v - centre) @ axes * stretch
    return dict(g, vertices=w, p=centre, q=R.from_matrix(axes).as_quat()), 1.0 / stretch


class Physics:
    def __init__(self, cfg):
        self.cfg = cfg
        self.sim = omni.physx.get_physx_simulation_interface()
        self.api = omni.physx.get_physx_interface()
        self.cache = UsdUtils.StageCache.Get()
        self.stage = None
        self.id = None
        self.dt = 1 / cfg.physics_hz
        self.subscription = self.api.subscribe_physics_step_events(self._on_step)

    def _on_step(self, dt):
        self.events += 1
        self.event_seconds += float(dt)

    def close(self):
        if self.id is not None:
            self.sim.detach_stage()
            self.cache.Erase(self.id)
            self.id = None
        self.stage = None

    def geom(self, path, g):
        t = g.get("type", "mesh")
        scale = None
        if t == "mesh":
            if path.startswith("/World/Stand/") and path.split("/")[3] in PLATES:
                g, scale = plate_frame(path.split("/")[3], g)
            z = UsdGeom.Mesh.Define(self.stage, path)
            p = z.GetPrim()
            z.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(g["vertices"], "f")))
            z.CreateFaceVertexCountsAttr([3] * len(g["faces"]))
            z.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.array(g["faces"], "i").ravel()))
            z.CreateSubdivisionSchemeAttr("none")
            P.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
        elif t == "box":
            z = UsdGeom.Cube.Define(self.stage, path)
            z.CreateSizeAttr(1.0)
            p = z.GetPrim()
        else:
            z = UsdGeom.Sphere.Define(self.stage, path)
            z.CreateRadiusAttr(float(g["size"]))
            p = z.GetPrim()
        z.AddTransformOp().Set(xf(shape_pose(g)))
        if scale is not None:
            z.AddScaleOp().Set(Gf.Vec3f(*scale.tolist()))
        if t == "box":
            z.AddScaleOp().Set(Gf.Vec3f(*np.asarray(g["size"]).tolist()))
        P.CollisionAPI.Apply(p)
        x = X.PhysxCollisionAPI.Apply(p)
        x.CreateContactOffsetAttr(0.00008)
        x.CreateRestOffsetAttr(0.0)
        bind = UsdShade.MaterialBindingAPI.Apply(p)
        rubber = path.startswith("/World/Robot/") and path.split("/")[3] in RUBBER_PADS
        bind.Bind(self.pad if rubber else self.material, materialPurpose="physics")

    def reset(self, specs, links):
        self.close()
        self.items = specs
        self.kine = {}
        self.dyn = {}
        self.tick = 0
        self.elapsed = 0.0
        self.events = 0
        self.event_seconds = 0.0
        self.stage = stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        w = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(w.GetPrim())
        scene = P.Scene.Define(stage, "/World/Physics")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        px = X.PhysxSceneAPI.Apply(scene.GetPrim())
        px.CreateEnableGPUDynamicsAttr(False)
        px.CreateBroadphaseTypeAttr("SAP")
        px.CreateTimeStepsPerSecondAttr(self.cfg.physics_hz)
        px.CreateSolverTypeAttr("TGS")
        px.CreateEnableEnhancedDeterminismAttr(True)

        def material(name, mu):
            m = UsdShade.Material.Define(stage, "/World/" + name)
            a = P.MaterialAPI.Apply(m.GetPrim())
            a.CreateStaticFrictionAttr(mu)
            a.CreateDynamicFrictionAttr(mu)
            a.CreateRestitutionAttr(0.0)
            X.PhysxMaterialAPI.Apply(m.GetPrim()).CreateFrictionCombineModeAttr("max")
            return m

        self.material = material("regular", 0.57)
        self.pad = material("rubber", 1.1)
        for k, gs in STAND.items():
            for i, g in enumerate(gs):
                self.geom(f"/World/Stand/{k}/h{i}", g)
        if self.cfg.robot:
            for k, T in links.items():
                p = UsdGeom.Xform.Define(stage, "/World/Robot/" + k)
                tr = p.AddTransformOp()
                tr.Set(xf(T))
                self.kine[k] = tr
                P.RigidBodyAPI.Apply(p.GetPrim()).CreateKinematicEnabledAttr(True)
            for name, g in robot_shapes():
                self.geom("/World/Robot/" + name + "/" + g["name"], g)
        for k, s in specs.items():
            node = UsdGeom.Xform.Define(stage, "/World/Props/" + k)
            p = node.GetPrim()
            write_pose(p, s["pose"])
            if not s["fixed"]:
                a = P.RigidBodyAPI.Apply(p)
                com, moments, axes = mass_frame(s)
                spin = np.cross(s["velocity"][3:], s["pose"][:3, :3] @ com)
                a.CreateVelocityAttr(Gf.Vec3f(*(s["velocity"][:3] + spin).tolist()))
                a.CreateAngularVelocityAttr(Gf.Vec3f(*np.rad2deg(s["velocity"][3:]).tolist()))
                mass = P.MassAPI.Apply(p)
                mass.CreateMassAttr(s["mass"])
                if moments is not None:
                    q = R.from_matrix(axes).as_quat()
                    mass.CreateCenterOfMassAttr(Gf.Vec3f(*com.tolist()))
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments.tolist()))
                    mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]), *q[:3].tolist()))
                X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
                b = X.PhysxRigidBodyAPI.Apply(p)
                b.CreateSleepThresholdAttr(0.0)
                b.CreateLinearDampingAttr(0.0)
                b.CreateAngularDampingAttr(0.0)
                b.CreateSolverPositionIterationCountAttr(12)
                b.CreateSolverVelocityIterationCountAttr(4)
                self.dyn[k] = (node, a, com)
            for j, g in enumerate(shapes(s)):
                self.geom(f"/World/Props/{k}/g{j}", g)
        layer = stage.GetRootLayer()
        self.writers = {
            k: layer.GetAttributeAtPath(op.GetAttr().GetPath()) for k, op in self.kine.items()
        }
        self.id = self.cache.Insert(stage)
        if not self.sim.attach_stage(self.id.ToLongInt()):
            raise RuntimeError("PhysX stage attach failed")
        return self.state()

    def advance(self, n, frames):
        dt = self.dt
        poses = None
        if frames is not None:
            poses = [
                (w, frames[k].transpose(0, 2, 1).reshape(n, 16).tolist())
                for k, w in self.writers.items()
            ]
        for i in range(n):
            if poses:
                # The authoring layer is private. Submit one USD change notice per physics substep.
                # Never step PhysX or query composed USD inside the Sdf block.
                with Sdf.ChangeBlock():
                    for writer, values in poses:
                        writer.default = Gf.Matrix4d(*values[i])
            self.sim.simulate(dt, self.tick * dt)
            self.sim.fetch_results()
            self.elapsed += dt
            self.tick += 1
        self.api.update_transformations(False, True, True, False)
        return self.state()

    def state(self):
        states = {}
        contacts = []
        for k, s in self.items.items():
            pose = s["pose"]
            vel = s["velocity"]
            if k in self.dyn:
                node, body, com = self.dyn[k]
                pose = np.asarray(node.GetLocalTransformation()).T.copy()
                w = np.deg2rad(np.array(body.GetAngularVelocityAttr().Get(), float))
                v = np.array(body.GetVelocityAttr().Get(), float)
                if s["kind"] == "piece":
                    x, y, z = pose[:3, :3] @ com
                    v -= np.array([w[1] * z - w[2] * y, w[2] * x - w[0] * z, w[0] * y - w[1] * x])
                vel = np.concatenate((v, w))
            states[k] = dict(pose=pose, velocity=vel)
        if self.tick and self.dyn:
            head, data = self.sim.get_contact_report()[:2]

            def key(i):
                return str(PhysicsSchemaTools.intToSdfPath(i)).split("/")[3]

            # Explicit Float3 components avoid an expensive Python iteration protocol
            # in carb. Read the contact normal only once, without thinning the manifold.
            for h in head:
                a, b = key(h.collider0), key(h.collider1)
                for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    d = data[j]
                    p, n, f = d.position, d.normal, d.impulse
                    normal = np.array([-n.x, -n.y, -n.z])
                    force = float(abs(np.dot([f.x, f.y, f.z], normal)) / self.dt)
                    contacts.append(
                        dict(
                            a=a,
                            b=b,
                            pos=np.array([p.x, p.y, p.z]),
                            normal=normal,
                            separation=float(d.separation),
                            normal_N=force,
                        )
                    )
        return dict(
            objects=states,
            contacts=contacts,
            solver_time=self.elapsed,
            physics_events=self.events,
            callback_time=self.event_seconds,
        )

    def export(self, name):
        return self.stage.GetRootLayer().Export(str(ART / (name + ".usdc")))
