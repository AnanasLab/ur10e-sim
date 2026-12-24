"""Headless PhysX batch benchmark for the exact Sorbonne stand, no rendering."""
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
p.add_argument('--probe',action='store_true')
p.add_argument('--route',choices=['host','cuda','pose','inherit','usd','posevel'],default='host')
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
from sorbonne import Config
from sorbonne.model import fk, last, objects, mass_frame
from sorbonne.paths import read, RESULT, ROOT
from sorbonne.physx import Physics
settings=carb.settings.get_settings()
settings.set_bool('/physics/suppressReadback',direct)
from omni.physx.bindings import _physx as bindings
if opt.probe:
    log('API',[(k,getattr(bindings,k))for k in dir(bindings)if ('THREAD' in k or 'GPU' in k) and k.startswith('SETTING')])
    for it in (omni.physx.get_physx_interface(),omni.physx.get_physx_simulation_interface()):
        log('methods',[k for k in dir(it)if any(p in k for p in ('gpu','thread','kinematic','stat','scene','device'))])
if opt.px_threads>=0:
    omni.physx.get_physx_interface().set_thread_count(opt.px_threads)
log("threads",settings.get(bindings.SETTING_NUM_THREADS),"requested",opt.px_threads,
     "flag",omni.physx.get_physx_interface().get_overwrite_gpu_setting(), "ordinal",device if 'device'in globals() else '')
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
class Detached:
    def attach_stage(self,i):return True
class Batch(Physics):
    def state(self):return None
    def open(self,n):
        self.n=n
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
        orig=UsdGeom.Xform.Define(stage,src)
        with Sdf.ChangeBlock():
            edit=Sdf.BatchNamespaceEdit()
            for group in ('Stand','Robot','Props'):
                edit.Add('/World/'+group,src+'/'+group)
            assert stage.GetRootLayer().Apply(edit)
        self.xyz=np.zeros((n,3),np.float32)
        side=math.ceil(n**.5)
        for i in range(1,n):
            x=UsdGeom.Xform.Define(stage,base+str(i))
            x.GetPrim().GetInherits().AddInherit(src)
            if not opt.env_ids:
                self.xyz[i]=[(i%side)*4,(i//side)*4,0]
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
        if opt.probe:log('extras', [k for k in dir(omni.physx) if 'stat' in k or 'gpu' in k])
        log('VIEW',sid,n,self.sv.device,self.sv.device_ordinal)
        assert self.sv.device_ordinal==(0 if direct else -1)
        self.arm=self.sv.create_rigid_body_view('/World/envs/env_*/Robot/*')
        self.pcs=self.sv.create_rigid_body_view('/World/envs/env_*/Props/piece_*')
        log('bodies',self.arm.count,self.pcs.count)
        assert self.pcs.count==32*n and self.arm.count==len(links)*n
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
        assert not any(np.count_nonzero(s['velocity'])for s in spec.values())
        self.q0=self.arm.get_transforms().numpy().copy()
        self.p0=wp.array(self.start,device=device)
        self.vel0=wp.array(self.v0,device=device)
        self.r0=wp.array(self.q0,device=device)
        self.action=[]
        self.usd=opt.route in ['inherit','usd']
        if self.usd:
            self.writers=[]
            for j in range(1 if opt.route=='inherit' else self.n):
                for k in links:
                    attr=stage.GetPrimAtPath(base+str(j)+'/Robot/'+k).GetAttribute('xformOp:transform')
                    attr.Set(attr.Get())
                    self.writers.append((stage.GetRootLayer().GetAttributeAtPath(attr.GetPath()), self.names.index(k)))
            def to_usd(values):
                mat=np.tile(np.eye(4),(len(values),1,1))
                mat[:,:3,3]=values[:,:3]
                mat[:,:3,:3]=R.from_quat(values[:,3:]).as_matrix()
                return [Gf.Matrix4d(*m.T.ravel().tolist())for m in mat]
            self.pose_list=[to_usd(vec(np.stack(list(links.values()))))]+[to_usd(row)for row in targets]
        self.vels=[]
        allposes=np.concatenate((vec(np.stack(list(links.values())))[None],targets))
        for t in range(240):
            x=targets[t,self.ak].copy()
            x[:,:3]+=self.xyz[self.ai]
            self.action.append(wp.array(x,device=device))
            if opt.route=='posevel':
                u1=R.from_quat(allposes[t+1,:,3:])
                u0=R.from_quat(allposes[t,:,3:])
                om=(u1*u0.inv()).as_rotvec()*240
                v=np.c_[(allposes[t+1,:,:3]-allposes[t,:,:3])*240,om].astype(np.float32)
                self.vels.append(wp.array(v[self.ak],device=device))
        sync()
        pa=observed[:,:3]-self.xyz[self.pi]
        qa=self.q0[:,:3]-self.xyz[self.ai]
        pd=np.max(np.abs(pa-np.array([spec[self.pnames[k]]['pose'][:3,3]for k in self.pk])))
        qd=np.max(np.abs(qa-np.array([links[self.names[k]][:3,3]for k in self.ak])))
        log('origin_error',pd,qd,'start',self.start[0].tolist())
        assert pd<2e-3 and qd<5.e-5
    def author(self,step):
        poses=self.pose_list[step]
        with Sdf.ChangeBlock():
            for attr,k in self.writers:attr.default=poses[k]
    def clear(self):
        if self.usd:self.author(0)
        else:
            self.arm.set_transforms(self.r0,self.ids)
            if opt.route not in ('pose','posevel'): self.arm.set_kinematic_targets(self.r0,self.ids)
        self.pcs.set_transforms(self.p0,self.idx)
        self.pcs.set_velocities(self.vel0,self.idx)
        self.sv.flush()
        self.stepzero=self.events
        for i in range(64):
            self.sim.simulate(self.dt,self.tick*self.dt)
            self.sim.fetch_results()
            self.tick+=1
        sync()
        assert self.events-self.stepzero==64,(self.events,self.stepzero)
    def run(self):
        self.clear()
        before=self.events
        states=[]
        vel=[]
        sync()
        t=clock()
        for i,c in enumerate(self.action):
            if self.usd:self.author(i+1)
            elif opt.route=='posevel':
                self.arm.set_transforms(c,self.ids)
                self.arm.set_velocities(self.vels[i],self.ids)
            elif opt.route=='pose':self.arm.set_transforms(c,self.ids)
            else:self.arm.set_kinematic_targets(c,self.ids)
            self.sim.simulate(self.dt,self.tick*self.dt)
            self.sim.fetch_results()
            self.tick+=1
            if (i+1)%16==0:
                if opt.probe:vel.append(self.arm.get_velocities().numpy().copy())
                states.append((self.pcs.get_transforms().numpy().copy(),self.pcs.get_velocities().numpy().copy()))
        sync()
        dt=clock()-t
        assert self.events-before==240
        end=self.arm.get_transforms().numpy().copy()
        if opt.probe:
            err=np.max(np.abs(np.array(vel)[:,:,:3]-(targets[15::16,self.ak,:3]-targets[14::16,self.ak,:3])*240))
            log('arm velocity check',err, np.max(np.abs(vel)))
        qerr=np.max(np.abs(end[:,:3]-self.xyz[self.ai]-targets[-1,self.ak,:3]))
        pos=states[-1][0][:,:3]-self.xyz[self.pi]
        shift=np.linalg.norm(pos-(self.start[:,:3]-self.xyz[self.pi]),axis=1)
        log('RESULT',opt.device,self.n,'wall',round(dt,5),'SPS',round(self.n/dt,3),'arm',qerr,'drift',np.percentile(shift,[0,50,100]).tolist())
        assert qerr<1.e-4 and np.isfinite(pos).all(),(self.n,qerr)
        return dt
    def shutdown(self):
        sid=self.id.ToLongInt()
        self.action=[]
        self.pcs=self.arm=self.sv=None
        gc.collect()
        self.close()
        if self.rep is not None:self.rep.unregister_replicator(sid)

def main():
    for n in opt.counts:
        t=clock()
        sim=Batch(cfg)
        sim.open(n)
        log('init_s',n,round(clock()-t,3))
        for _ in range(opt.runs+1):sim.run()
        sim.shutdown()
        del sim
        gc.collect()

code=0
try:main()
except BaseException:
    traceback.print_exc()
    code=1
log('DONE',code)
app.close(wait_for_replicator=False)
sys.exit(code)

