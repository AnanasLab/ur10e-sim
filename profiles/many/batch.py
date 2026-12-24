"""PhysX replay of the Sorbonne stand with optional synchronized four-view output."""
import argparse, sys, os, time, gc, json, statistics, traceback, math
from pathlib import Path
from time import perf_counter as clock
p=argparse.ArgumentParser()
p.add_argument('device',choices=['cpu','gpu'])
p.add_argument('counts',nargs='+',type=int)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--threads',type=int,default=16)
p.add_argument('--runs',type=int,default=5)
p.add_argument('--simple',action='store_true')
p.add_argument('--env-ids',action='store_true')
p.add_argument('--no-report',action='store_true')
p.add_argument('--push',action='store_true')
p.add_argument('--lag',type=int,default=0)
p.add_argument('--bare',action='store_true')
p.add_argument('--fresh',action='store_true')
p.add_argument('--usd',action='store_true')
p.add_argument('--active',action='store_true')
p.add_argument('--render',choices=['studio','fast','draft'])
p.add_argument('--workers',type=int,default=10)
p.add_argument('--threads-view',type=int,default=0)
p.add_argument('--force',action='store_true')
p.add_argument('--save-trace',action='store_true')
p.add_argument('--route',choices=['host','pose','posevel','proxy'],default='host')
p.add_argument('--px-threads',type=int,default=-1)
opt=p.parse_args()
sys.argv=sys.argv[:1]
opt.out.mkdir(exist_ok=True,parents=True)
gpu=opt.device=='gpu'
direct=gpu and opt.route!='host'
def log(*a):print('BATCH',*a,flush=True)
def dump(f,obj):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(f)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'disable_viewport_updates':True,
                   'enable_crashreporter':False,'limit_cpu_threads':opt.threads})
import carb, omni.physx, omni.physics.tensors as tensors
import numpy as np
from pxr import Sdf, UsdGeom, UsdPhysics as P, PhysxSchema as X, Gf
import warp as wp
from scipy.spatial.transform import Rotation as R
from sorbonne import Config, Q0
from pxr import PhysicsSchemaTools
import resource, subprocess
from sorbonne.model import fk, last, objects, mass_frame
from sorbonne.paths import read, RESULT, ROOT
from sorbonne.physx import Physics
settings=carb.settings.get_settings()
settings.set_bool('/physics/suppressReadback',direct)
settings.set_bool('/physics/updateToUsd',opt.usd)
from omni.physx.bindings import _physx as bindings
if opt.px_threads>=0:
    omni.physx.get_physx_interface().set_thread_count(opt.px_threads)
log("threads",settings.get(bindings.SETTING_NUM_THREADS),"requested",opt.px_threads,
     "flag",omni.physx.get_physx_interface().get_overwrite_gpu_setting(), "requested backend",opt.device)
wp.init()
device='cuda:0' if direct else 'cpu'
def sync():
    if direct:wp.synchronize_device(device)
def vec(ts):
    r=R.from_matrix(ts[...,:3,:3].reshape(-1,3,3)).as_quat().reshape(*ts.shape[:-2],4)
    return np.concatenate([ts[...,:3,3],r],-1).astype(np.float32)
def load_case():
    c=read(RESULT/'cases/003656/case.json')
    seq=read(RESULT/'motion/003656/sequence.json')['rows']
    assert len(seq)==16 and c['led']
    cfg=Config(engine='isaac',quality='off',seed=1209,chess=True,led=True)
    spec=objects(cfg,dict(c['placement'],q=seq[0]['q'],pre=seq[0]['pre']))
    links=last(fk(np.asarray(seq[0]['q']),seq[0]['pre']))
    ticks=[]
    for a,b in zip(seq,seq[1:]):
        w=np.arange(1,17)/16
        qa,qb=np.asarray(a['q']),np.asarray(b['q'])
        f=fk(qa+w[:,None]*(qb-qa),a['pre']+w*(b['pre']-a['pre']))
        ticks.append(vec(np.stack([f[k]for k in links],1)))
    return cfg,spec,links,np.concatenate(ticks)
cfg,spec,links,targets=load_case()
def tip_case(speed=3.,pre=120.,gap=.0015,side=0,radius=.005):
    names=['left_inner_finger_pad','right_inner_finger_pad']
    a=last(fk(Q0,pre))
    aa,bb=a[names[side]][:3,3],a[names[1-side]][:3,3]
    axis=(bb-aa)/np.linalg.norm(bb-aa)
    pos=aa+axis*(.00375+radius+gap)
    initial=np.r_[np.zeros(3),[.25,-.4,.15]]
    obj=dict(name='probe',kind='sphere',size=radius,mass=.003,velocity=initial,pos=pos)
    poses=fk(np.tile(Q0,(16,1)),pre+speed*np.arange(16))
    return obj,axis,vec(np.stack(list(poses.values()),1))
if opt.push:
    cfg=Config(engine='isaac',quality='off',physics_hz=240,hz=240)
    obj0,axis,tip=tip_case()
    spec=objects(cfg,dict(objects=[obj0]))
    links=last(fk(Q0,120))
    targets=tip[1:]
class Detached:
    def attach_stage(self,i):return True
class Batch(Physics):
    def state(self):return None
    def open(self,n):
        self.n=n
        self.views=None
        real=self.sim
        self.sim=Detached()
        super().reset(spec,links)
        self.sim=real
        stage=self.stage
        px=X.PhysxSceneAPI.Get(stage,'/World/Physics')
        px.CreateEnableGPUDynamicsAttr(gpu)
        px.CreateBroadphaseTypeAttr('GPU' if gpu else 'SAP')
        if opt.env_ids:
            stage.GetPrimAtPath('/World/Physics').CreateAttribute('physxScene:envIdInBoundsBitCount',Sdf.ValueTypeNames.Int).Set(4)
        if opt.no_report:
            for k in spec:
                if not spec[k]['fixed']:
                    stage.GetPrimAtPath('/World/Props/'+k).RemoveAPI(X.PhysxContactReportAPI)
        folder='/World/envs'
        base=folder+'/env_'
        src=base+'0'
        UsdGeom.Xform.Define(stage,folder)
        UsdGeom.Xform.Define(stage,src)
        with Sdf.ChangeBlock():
            edit=Sdf.BatchNamespaceEdit()
            for group in ('Stand','Robot','Props'):
                edit.Add('/World/'+group,src+'/'+group)
            assert stage.GetRootLayer().Apply(edit)
        if opt.route=='proxy':
            for key in links:
                body=stage.GetPrimAtPath(src+'/Robot/'+key)
                P.RigidBodyAPI(body).GetKinematicEnabledAttr().Set(False)
                api=X.PhysxRigidBodyAPI.Apply(body)
                api.CreateDisableGravityAttr(True)
                api.CreateLinearDampingAttr(0.)
                api.CreateAngularDampingAttr(0.)
                api.CreateSleepThresholdAttr(0.)
                api.CreateSolverPositionIterationCountAttr(12)
                api.CreateSolverVelocityIterationCountAttr(4)
                mass=P.MassAPI.Apply(body)
                mass.CreateMassAttr(1000.)
                mass.CreateCenterOfMassAttr(Gf.Vec3f(0.))
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(100.))
                mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
            # The replay links should only push free objects, never each other.
            grp=P.CollisionGroup.Define(stage,'/World/Fixed')
            coll=grp.GetCollidersCollectionAPI()
            local=['/Robot','/Stand']+['/Props/'+k for k in spec if spec[k]['fixed']]
            coll.CreateIncludesRel().SetTargets([base+str(j)+key for j in range(n)for key in local])
            grp.CreateFilteredGroupsRel().AddTarget(grp.GetPath())
        self.xyz=np.zeros((n,3),np.float32)
        side=math.ceil(n**.5)
        for i in range(1,n):
            x=UsdGeom.Xform.Define(stage,base+str(i))
            x.GetPrim().GetInherits().AddInherit(src)
            if not opt.env_ids:
                def stride(x): return ((x+1)//2)*(1 if x%2 else -1)
                self.xyz[i]=[stride(i%side)*4,stride(i//side)*4,0]
                x.AddTranslateOp().Set(Gf.Vec3d(*self.xyz[i].tolist()))
        sid=self.id.ToLongInt()
        self.rep=None
        if n>1 and not opt.simple:
            self.rep=omni.physx.get_physx_replicator_interface()
            def attach(_):return [folder]
            def replicate(t):self.rep.replicate(t,src,n-1,opt.env_ids,False)
            def rename(path,i):return base+str(i+1)
            self.cb=(attach,replicate,rename)
            self.rep.register_replicator(sid,*self.cb)
        assert self.sim.attach_stage(sid)
        self.sv=tensors.create_simulation_view('warp',sid)

        log('VIEW',sid,n,self.sv.device,self.sv.device_ordinal)
        assert self.sv.device_ordinal==(0 if direct else -1)
        self.arm=self.sv.create_rigid_body_view('/World/envs/env_*/Robot/*')
        self.pcs=self.sv.create_rigid_body_view('/World/envs/env_*/Props/probe' if opt.push else '/World/envs/env_*/Props/piece_*')
        log('bodies',self.arm.count,self.pcs.count)
        assert self.pcs.count==(1 if opt.push else 32)*n and self.arm.count==len(links)*n
        self.names=list(links)
        self.pnames=sorted(k for k in spec if not spec[k]['fixed'])
        def ordering(view,names):
            paths=view.prim_paths
            ix=np.array([int(p.split('/')[3].split('_')[1])for p in paths])
            col=np.array([names.index(p.rsplit('/',1)[1])for p in paths])
            assert len(np.unique(ix*len(names)+col))==len(ix) and max(ix)==n-1
            return ix,col,np.argsort(ix*len(names)+col)
        self.ai,self.ak,self.ao=ordering(self.arm,self.names)
        self.pi,self.pk,self.po=ordering(self.pcs,self.pnames)
        self.ids=wp.array(np.arange(self.arm.count,dtype=np.uint32),device=device)
        self.idx=wp.array(np.arange(self.pcs.count,dtype=np.uint32),device=device)
        self.sim.simulate(self.dt,0.)
        self.sim.fetch_results()
        self.tick+=1
        self.start=vec(np.stack([spec[self.pnames[k]]['pose']for k in self.pk]))
        self.start[:,:3]+=self.xyz[self.pi]
        observed=self.pcs.get_transforms().numpy().copy()
        assert np.max(np.abs(observed[:,:3]-self.start[:,:3]))<.002
        self.v0=np.zeros((len(self.pk),6),np.float32)
        if not opt.push:assert not any(np.count_nonzero(s['velocity'])for s in spec.values())
        self.q0=vec(np.stack(list(links.values())))[self.ak]
        self.q0[:,:3]+=self.xyz[self.ai]
        seen=self.arm.get_transforms().numpy().copy()
        log('initial_offset',float(np.max(np.abs(seen[:,:3]-self.q0[:,:3]))))
        elevated=self.start.copy()
        elevated[:,2]+=.008
        self.high=wp.array(elevated,device=device)
        self.p0=wp.array(self.start,device=device)
        self.vel0=wp.array(self.v0,device=device)
        self.r0=wp.array(self.q0,device=device)
        self.com=self.arm.get_coms().numpy().copy().reshape(-1,7)[self.ao].reshape(n,-1,7)[0,:,:3].astype(float)
        self.arm_zero=wp.zeros((self.arm.count,6),dtype=wp.float32,device=device)
        self.max_q0=float(np.max(np.abs(self.q0[:,:3]-self.xyz[self.ai]-vec(np.stack(list(links.values())))[self.ak,:3])))
        assert self.max_q0<1.e-4
        self.stats0=self.stats()
        log('stats',self.stats0)
        self.nv0=self.nv()
        assert self.stats0['ok'] and ((self.stats0['gpu_mem_heap_solver']>0)==gpu)
    def nv(self):
        try:
            s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=8).strip().splitlines()[0]
            vals=[int(k)for k in s.split(',')]
            mem=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/1024
            return dict(board_mib=vals[0],free_mib=vals[1],temp_c=vals[2],host_free_mib=mem)
        except Exception as exc:
            log('nv error',repr(exc))
            return {}
    def stats(self):
        info=bindings.PhysicsSceneStats()
        iface=omni.physx.get_physx_statistics_interface()
        path=PhysicsSchemaTools.sdfPathToInt(Sdf.Path('/World/Physics'))
        ok=iface.get_physx_scene_statistics(self.id.ToLongInt(),path,info)
        return dict(ok=bool(ok),**{k:int(getattr(info,k))for k in dir(info)if k.startswith("nb_") or k in ('gpu_mem_heap','gpu_mem_heap_solver','gpu_mem_rigid_contact_count','gpu_mem_heap_broadphase')})
    def velocities(self,frames):
        # Linear kinematic velocities are velocities of the COM, not of the USD origin.
        num=len(frames)
        rots=R.from_quat(frames[:,:,3:].reshape(-1,4))
        centers=rots.apply(np.tile(self.com,(num,1))).reshape(num,-1,3)+frames[:,:,:3]
        vel=(centers[1:]-centers[:-1])/self.dt
        a=R.from_quat(frames[1:,:,3:].reshape(-1,4))
        b=R.from_quat(frames[:-1,:,3:].reshape(-1,4))
        ang=(a*b.inv()).as_rotvec().reshape(num-1,-1,3)/self.dt
        return np.concatenate([vel,ang],axis=2).astype(np.float32)
    def pack(self,frame):
        p=frame[self.ak].copy()
        p[:,:3]+=self.xyz[self.ai]
        return wp.array(p,device=device)
    def set_arm(self,p,v=None):
        if opt.route=='host':
            self.arm.set_kinematic_targets(p,self.ids)
        else:
            self.arm.set_transforms(p,self.ids)
            if opt.route in ('posevel','proxy'):
                self.arm.set_velocities(v,self.ids)
    def advance(self):
        self.sim.simulate(self.dt,self.tick*self.dt)
        self.sim.fetch_results()
        self.tick+=1
    def push(self):
        # Nominal 5 mm ball and held-out relative displacements on both pads.
        data=[]
        held=read(RESULT/'contact-held.json')
        cases=[[3.,120.,.0015,0],[3.,120.,.0015,1]]
        cases+= [a for a in held['cases'] if (len(a)<5 or a[4]==.005)]
        for idx,c in enumerate([[0.,120.,.0015,0]]+cases):
            obj,axis,poses=tip_case(*c)
            vs=self.velocities(poses)
            positions=self.start.copy();positions[:,:3]=self.xyz[self.pi]+obj["pos"]
            v0=self.v0.copy();v0[:]=obj["velocity"]
            q0=self.pack(poses[0])
            self.arm.set_transforms(q0,self.ids)
            self.set_arm(q0,self.arm_zero)
            self.pcs.set_transforms(wp.array(positions,device=device),self.idx)
            self.pcs.set_velocities(wp.array(v0,device=device),self.idx)
            move=np.arange(self.n)%2==0
            values=[]; velocities=[]; al=[]
            for j in range(15):
                q=np.where(move[self.ai,None],poses[j if opt.route=='proxy' else j+1-opt.lag,self.ak],poses[0,self.ak])
                q[:,:3]+=self.xyz[self.ai]
                v=np.where(move[self.ai,None],vs[j,self.ak],0.).astype(np.float32)
                self.set_arm(wp.array(q,device=device),wp.array(v,device=device))
                self.advance()
                now=self.pcs.get_transforms().numpy()[self.po,:3]-self.xyz
                dz=np.array([0,0,-9.81*(j+1)*(j+2)/(2*240**2)])
                values.append(((now-obj['pos']-dz)@axis)*1000)
                velocities.append(self.pcs.get_velocities().numpy()[self.po,:3].copy()@axis)
                actual=self.arm.get_velocities().numpy()
                al.append(float(np.max(np.abs(actual-v))))
            vals=np.stack(values,axis=1)
            assert np.isfinite(vals).all()
            row=dict(test=c,observed=vals.tolist(),velocity=np.stack(velocities,axis=1).tolist(),vel_err=max(al))
            if idx in (1,2):
                k=['left','right'][idx-1]
                ref=read(RESULT/f'contact-isaac-{k}.json')
                qref=np.array([x['displacement_mm'] for x in ref['sweep']])
                row['single']=qref.tolist()
                row['vs_single_rmse']=float(np.sqrt(np.mean((vals[move]-qref)**2)))
            data.append(row)
            log('probe',idx,'final_mm',np.round(vals[:4,-1],4).tolist(),'v_err',round(max(al),6),'rmse',row.get('vs_single_rmse','-'))
        dump(opt.out/f'push-{self.n}.json',dict(backend=opt.device,route=opt.route,env_ids=opt.env_ids,lag=opt.lag,n=self.n,stats=self.stats(),results=data))
    def prepare(self):
        # The same control trace as Env.step, with FK calculated once beforehand.
        self.frames=np.concatenate([vec(np.stack(list(links.values())))[None],targets])
        self.expected=self.velocities(self.frames)
        self.action=[]
        self.arm_initial=self.pack(self.frames[0])
        for j in range(240):
            q=self.pack(self.frames[j if opt.route=='proxy' else j+1])
            v=wp.array(self.expected[j,self.ak],device=device) if opt.route!='host' else None
            self.action.append((q,v))
        if opt.force:
            self.forces=self.sv.create_rigid_contact_view('/World/envs/env_*/Props/piece_*')
            log('forces',self.forces.sensor_count)
            assert self.forces.sensor_count==self.pcs.count
        else:self.forces=None
        if opt.render:
            assert not opt.bare and opt.workers>0
            from viewpool import ViewPool
            self.views=ViewPool(self.n,opt.workers,opt.render,'isaac',opt.out,opt.threads_view)
            robot,piece=self.order_images(self.q0,self.start)
            self.views.challenge(robot,piece)
        self.reference=np.load(RESULT/'bench/isaac/off/trajectory.npy',allow_pickle=False)[3,:,2:,:16].reshape(15,32,4,4)
        assert sorted(spec)[2:]==self.pnames
        sync()
    def order_images(self,robot,piece):
        q=robot[self.ao].reshape(self.n,20,7)
        p=piece[self.po].reshape(self.n,32,7)
        if not opt.env_ids:
            q[:,:,:3]-=self.xyz[:,None]
            p[:,:,:3]-=self.xyz[:,None]
        return q,p
    def restore(self,settle=64):
        self.arm.set_transforms(self.arm_initial,self.ids)
        self.set_arm(self.arm_initial,self.arm_zero)
        if opt.fresh and settle:
            self.pcs.set_transforms(self.high,self.idx)
            self.pcs.set_velocities(self.vel0,self.idx)
            for _ in range(3):self.advance()
        self.pcs.set_transforms(self.p0,self.idx)
        self.pcs.set_velocities(self.vel0,self.idx)
        t0=self.events
        for _ in range(settle):
            if opt.route=='proxy':self.set_arm(self.arm_initial,self.arm_zero)
            self.advance()
        sync()
        assert self.events-t0==settle
    def isolation(self):
        self.restore(0)
        # One pawn per world gets its own height. Other pawns keep their start.
        ids=np.where(self.pk==self.pnames.index('piece_a2'))[0]
        assert len(ids)==self.n
        target=self.start.copy()
        lift=(20+np.arange(self.n)%19)*.001
        target[ids,2]+=lift[self.pi[ids]]
        self.pcs.set_transforms(wp.array(target,device=device),self.idx)
        self.pcs.set_velocities(self.vel0,self.idx)
        for t in range(8):
            if opt.route=='proxy':self.set_arm(self.arm_initial,self.arm_zero)
            self.advance()
        sync()
        v=self.pcs.get_velocities().numpy()[ids,:3].copy()
        xyz=self.pcs.get_transforms().numpy()[:,:3].copy()
        predicted=target[ids,:3].copy()
        predicted[:,2]-=9.81*36/240**2
        e=float(np.max(np.abs(xyz[ids]-predicted)))
        ev=float(np.max(np.abs(v-[0,0,-9.81*8/240])))
        mask=self.pk!=self.pnames.index('piece_a2')
        others=float(np.max(np.linalg.norm(xyz[mask]-self.start[mask,:3],axis=1)))
        log('isolation',self.n,e,ev,others)
        assert e<.00005 and ev<.003 and others<.004,(e,ev,others)
        return dict(drop_max_m=e,drop_max_m_s=ev,other_max_m=others,count=len(ids))
    def run(self,check=False):
        self.restore()
        if opt.active:
            self.pcs.set_transforms(self.drop_pack,self.idx)
            self.pcs.set_velocities(self.vel0,self.idx)
            sync()
        start=self.events
        arm_pos=[];arm_vel=[]
        count=self.pcs.count
        render_wall=0.;render_start=self.views.total if self.views else 0
        pose=np.zeros((15,count,7),dtype=np.float32) if check or not opt.bare else None
        vel=np.zeros((15,count,6),dtype=np.float32) if pose is not None else None
        force=np.zeros((15,count,3),dtype=np.float32) if opt.force else None
        sync()
        cpu=time.process_time()
        wall0=time.time()
        t=clock()
        for j,(q,v) in enumerate(self.action):
            self.set_arm(q,v)
            self.advance()
            if j%16==15 and pose is not None:
                idx=j//16
                pose[idx]=self.pcs.get_transforms().numpy()
                vel[idx]=self.pcs.get_velocities().numpy()
                if force is not None:force[idx]=self.forces.get_net_normal_contact_forces(self.dt).numpy()
                if self.views or check:arm_now=self.arm.get_transforms().numpy().copy()
                if self.views:
                    ts=clock()
                    self.views.render(*self.order_images(arm_now,pose[idx]))
                    render_wall+=clock()-ts
                    if check:self.views.inspect(idx+1)
                if check:
                    arm_pos.append(arm_now)
                    arm_vel.append(self.arm.get_velocities().numpy().copy())
        sync()
        dt=clock()-t
        wall1=time.time()
        cpu_s=time.process_time()-cpu
        assert self.events-start==240
        result=dict(n=self.n,sec=dt,begin_unix=wall0,end_unix=wall1,throughput=self.n/dt,ticks=self.events-start,cpu_s=cpu_s,
            rss_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
        if self.views:
            assert self.views.total-render_start==60*self.n
            result.update(render_wall=render_wall,rgb_images=self.views.total-render_start)
            if not check:self.views.verify_end()
        if pose is None:
            pos_end=self.pcs.get_transforms().numpy().copy()
            assert np.isfinite(pos_end).all()
            result['last_shift_mm']=float(np.max(np.linalg.norm(pos_end[:,:3]-self.start[:,:3],axis=1))*1000)
        else:
            assert np.isfinite(pose).all() and np.isfinite(vel).all()
            if force is not None:
                assert np.isfinite(force).all()
                result['force_nonzero_frac']=float((np.linalg.norm(force,axis=2)>.0005).mean())
                result['total_contact_N']=float(np.linalg.norm(force.sum(1),axis=1).mean()/self.n)
            xyz=pose[:,:,:3]-self.xyz[self.pi]
            refs=self.reference[:,:,:3,3][:,self.pk,:]
            error=np.linalg.norm(xyz-refs,axis=2)*1000
            shift=np.linalg.norm(pose[:,:,:3]-self.start[:,:3],axis=2)*1000
            qa=np.linalg.norm(pose[:,:,3:],axis=-1)
            assert np.max(np.abs(qa-1))<.001
            up=1.-2.*np.sum(pose[:,:,3:5]**2,axis=-1)
            result.update(shift_max_mm=float(shift.max()),err_max_mm=float(error.max()),
                err_med_mm=float(np.median(error)),err_p99_mm=float(np.percentile(error,99)),
                upright=float(up.min()),max_speed=float(np.max(np.linalg.norm(vel[:,:,:3],axis=2))))
            if opt.active:
                drops=(self.drop_np[self.mask,2]-pose[0,self.mask,2]).astype(float)
                mse=float(np.max(np.abs(drops-9.81*16*17/(2*240**2))))
                vzmax=float(np.max(np.abs(vel[0,self.mask,2]+9.81*16/240)))
                final=float(np.max(np.linalg.norm(pose[-1,:,:3]-self.start[:,:3],axis=1)))
                result.update(first_drop_err_m=mse,first_vz_err=vzmax,last_shift_mm=final*1000)
                assert mse<.00012 and vzmax<.005 and final<.1,(mse,vzmax,final)
            if check:
                self.saved=pose[-1,:,:3].copy()
                if opt.save_trace:np.savez_compressed(opt.out/f'trace-{self.n}.npz',pose=pose,vel=vel,pi=self.pi,pk=self.pk,xyz=self.xyz)
                got=np.stack(arm_pos)
                got[:,:,:3]-=self.xyz[self.ai]
                want=targets[15::16,self.ak]
                rot=R.from_quat(got[:,:,3:].reshape(-1,4))*R.from_quat(want[:,:,3:].reshape(-1,4)).inv()
                actual=np.stack(arm_vel)
                result.update(arm_pos_max_mm=float(np.max(np.linalg.norm(got[:,:,:3]-want[:,:,:3],axis=2))*1000),
                    arm_rot_max_rad=float(np.max(rot.magnitude())),
                    arm_vel_max=float(np.max(np.abs(actual[:,:,:3]-self.expected[15::16,self.ak,:3]))),
                    arm_omega_max=float(np.max(np.abs(actual[:,:,3:]-self.expected[15::16,self.ak,3:]))))
            else:result['repeat_max_mm']=float(np.max(np.linalg.norm(pose[-1,:,:3]-self.saved,axis=1))*1000)
        return result
    def test(self):
        self.prepare()
        iso=self.isolation()
        if opt.active:
            # At the start of the timed second, release both ranks of pawns
            # from distinct, reproducible heights in every lane.
            self.mask=np.array([self.pnames[k][-1] in '27' for k in self.pk])
            assert self.mask.sum()==16*self.n and not opt.render and not opt.bare
            lift=((self.pi.astype(np.int64)*37+self.pk*13)%53+38)/1000.
            p=self.start.copy();p[self.mask,2]+=lift[self.mask]
            self.drop_np=p
            self.drop_pack=wp.array(p,device=device)
        gc.collect()
        warm=self.run(check=True)
        s=self.stats()
        log('warm',warm)
        log('after',s)
        assert s['ok'] and s['nb_kinematic_rigids']+s['nb_dynamic_rigids']==(20+32)*self.n
        assert s['nb_active_dynamic_rigids']>=32*self.n
        assert warm['arm_pos_max_mm']<.2 and warm['arm_rot_max_rad']<.01 and warm['arm_vel_max']<.02 and warm['arm_omega_max']<.02
        if not opt.active:assert warm['upright']>.95 and warm['shift_max_mm']<10.
        rows=[]
        memstart=self.nv()
        for i in range(opt.runs):
            row=dict(trial=i,**self.run())
            log('RESULT',opt.device,self.n,i,'wall',round(row['sec'],5),'SPS',round(row['throughput'],3),'shift',round(row.get('shift_max_mm',row.get('last_shift_mm',0)),4))
            if not opt.active:assert row.get('upright',1.)>.95 and row.get('shift_max_mm',row.get('last_shift_mm',0))<10.
            rows.append(row)
        dump(opt.out/f'{self.n}.json',dict(device=opt.device,route=opt.route,env_ids=opt.env_ids,threads=opt.threads,
            n=self.n,counts=opt.counts,px_threads=opt.px_threads,heldout='003656',release_root=str(ROOT),
            bare=opt.bare,force=opt.force,no_report=opt.no_report,tensor_device=str(self.sv.device),
            update_usd=opt.usd,clear_before_reset=opt.fresh,active=opt.active,
            view=self.views.report() if self.views else None,
            memory=[self.nv0,memstart,self.nv()],thread_setting=settings.get(bindings.SETTING_NUM_THREADS),
            initial_stats=self.stats0,arm_at_reset_mm=self.max_q0*1000,stats=s,isolation=iso,warmup=warm,rows=rows))
    def shutdown(self):
        if self.views:
            self.views.close()
            self.views=None
        sid=self.id.ToLongInt()
        self.action=[]
        self.forces=None
        self.pcs=self.arm=self.sv=None
        gc.collect()
        self.close()
        if self.rep is not None:self.rep.unregister_replicator(sid)
def main():
    for n in opt.counts:
        if not opt.push and (opt.out/f'{n}.json').exists():continue
        t=clock()
        sim=Batch(cfg)
        before=sim.nv()
        log('available',before)
        if before and (before['host_free_mib']<10000 or before['free_mib']<5000):
            raise RuntimeError('Insufficient memory headroom to open next batch')
        try:
            sim.open(n)
            log('init_s',n,round(clock()-t,3))
            if opt.push:sim.push()
            else:sim.test()
        finally:
            if sim.id is not None:sim.shutdown()
        del sim
        gc.collect()
code=0
try:main()
except BaseException:
    traceback.print_exc()
    code=1
if opt.px_threads>=0:
    omni.physx.get_physx_interface().set_thread_count(8)
log('DONE',code)
app.close(wait_for_replicator=False)
sys.exit(code)

