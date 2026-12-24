"""C++ MuJoCo replay from the released environment with exact state comparison."""
import ctypes as C,os,sys,subprocess,gc,time,resource,statistics,argparse,tempfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
import mujoco as mj
from sorbonne import Config,Env
from sorbonne.model import fk
from sorbonne.paths import ROOT, RESULT
from tests.benchmark import target
from pool import affinity,write

def build(tmp):
    libdir=Path(mj.__file__).resolve().parent
    library=next(libdir.glob('libmujoco.so.*'))
    so=tmp/'native.so'
    subprocess.run(['g++','-std=c++17','-fPIC','-O3','-fopenmp','-shared',str(Path(__file__).with_suffix('.cpp')),
        '-I'+str(libdir/'include'),str(library),'-Wl,-rpath,'+str(libdir),'-o',str(so)],check=True)
    lib=C.CDLL(str(so));p=C.c_void_p;i=C.c_int
    lib.create_batch.argtypes=[C.c_char_p,i,i,p,p,p];lib.create_batch.restype=p
    lib.rewind_batch.argtypes=[p,p,i];lib.rewind_batch.restype=i
    lib.step_batch.argtypes=[p,p,p,p,i];lib.step_batch.restype=i
    lib.frame_batch.argtypes=[p,p,p,p,i,p,p];lib.frame_batch.restype=i
    lib.close_batch.argtypes=[p];lib.close_batch.restype=None
    return lib
def ptr(a):
    assert a.flags['C_CONTIGUOUS']
    return a.ctypes.data
def control(model):
    start,actions=target()
    env=Env(Config(engine='mujoco',chess=True,quality='off',seed=1209,led=True))
    env.reset(options=start)
    for _ in range(4):env.step()
    b=env.backend
    assert (b.nq,b.nv)==(140,120)
    mj.mj_saveModel(b.m,str(model),None)
    init=np.ascontiguousarray(b.checkpoint()['integration'],dtype='f8')
    names=sorted(b.com)
    assert len(names)==32
    ids=np.asarray([(b.m.body(k).id,int(b.m.joint('free_'+k).dofadr[0]))for k in names],dtype='i4')
    offsets=np.asarray([b.com[k]for k in names],dtype='f8')
    cmds=[]
    for a,c in zip([start]+actions,actions):
        x=np.arange(1,17)/16
        qa,qb=np.array(a['q']),np.array(c['q'])
        f=fk(qa+x[:,None]*(qb-qa),a['pre']+x*(c['pre']-a['pre']))
        t=np.stack([f[k] for k in b.names],1)
        q=np.roll(R.from_matrix(t[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(16,-1,4),1,axis=2)
        cmds.append(np.concatenate([t[:,:,:3,3],q],2).reshape(16,b.nq))
    env.close()
    return init,ids,offsets,np.ascontiguousarray(np.concatenate(cmds),dtype='f8')
def validate(observed,com,ref):
    assert np.isfinite(observed).all()
    # Vectorized, in modest chunks so validation itself never needs many GiB.
    errors=[]
    for lo in range(0,observed.shape[1],32):
        p=observed[:,lo:lo+32]
        rot=R.from_quat(p[...,3:7].reshape(-1,4)).as_matrix().reshape(*p.shape[:-1],3,3)
        arm=np.einsum('...pij,pj->...pi',rot,com)
        v=p[...,7:10]-np.cross(p[...,10:13],arm)
        errors.append([np.max(abs(rot-ref[:,None,:,:16].reshape(15,1,32,4,4)[...,:3,:3])),
          np.max(np.abs(p[...,:3]-ref[:,None,:,3:12:4])),np.max(np.abs(v-ref[:,None,:,16:19])),
          np.max(np.abs(p[...,10:13]-ref[:,None,:,19:22]))])
    err=np.max(errors,axis=0)
    assert max(err[:2])<2.e-6 and max(err[2:])<2.e-5,err
    return dict(pose_err=float(max(err[:2])),vel_err=float(max(err[2:])))
def other_cpu():
    import psutil
    cursor = {}
    me=os.getpid()
    for pid in psutil.pids():
        if pid==me:continue
        try:
            t=psutil.Process(pid).cpu_times()
            cursor[pid]=t.user+t.system
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            continue
    return time.monotonic(),cursor

def outside(old,new):
    delta=sum(max(0.,v-old[1].get(pid,0.))for pid,v in new[1].items())
    return delta/max(0.001,new[0]-old[0])

def main(o,tmp):
    deadline=time.monotonic()+7200
    lib=build(tmp)
    cpus=affinity()
    limits=set(os.sched_getaffinity(0))
    model=tmp/'chess.mjb'
    st,ids,com,actions=control(model)
    ref=np.load(RESULT/'bench/mujoco/off/trajectory.npy',allow_pickle=False)[3,:,2:]
    o.out.mkdir(exist_ok=True,parents=True)
    for n in o.counts:
        path=o.out/f'{n}.json'
        if path.exists():continue
        w=min(len(cpus),o.workers,n)
        assigned=np.array(cpus[:w] if not o.unpinned else [-1]*w,dtype='i4')
        views=None
        if o.render:
            from viewpool import ViewPool
            views=ViewPool(n,o.render_workers,o.render,'mujoco',o.out)
        print('RUN',n,w,flush=True)
        sweep=lib.create_batch(os.fsencode(model),n,w,ptr(assigned),ptr(ids),ptr(com))
        assert sweep,'Allocation or affinity failure'
        try:
            rows=[];obs=np.zeros((15,n,32,13));contacts=np.zeros((15,n),dtype='i4')
            arm=np.empty((n,20,7),dtype=np.float64)
            forces=np.zeros((n,32,3),dtype=np.float64)
            if views is not None:
                assert lib.rewind_batch(sweep,ptr(st),st.size)==0
                assert not lib.frame_batch(sweep,ptr(actions),ptr(obs),ptr(contacts),0,ptr(arm),ptr(forces))
                views.challenge(arm,obs[0,:,:,:7])
            trial=-1;ready=False
            background=[];excluded=[];quiet_time=0.
            while trial<o.runs:
                if o.quiet and (trial==-1 or not ready):
                    ready=False
                    pause=time.monotonic()
                    while not ready:
                        if time.monotonic()>deadline:raise TimeoutError('No idle window in two hours')
                        probe=other_cpu()
                        time.sleep(.45)
                        ready=outside(probe,other_cpu())<=.50
                        if not ready:time.sleep(2.)
                    quiet_time+=time.monotonic()-pause
                assert lib.rewind_batch(sweep,ptr(st),st.size)==0
                gc.collect()
                if o.quiet:before_cpu=other_cpu()
                wall0=time.time(); user=time.process_time();t=time.perf_counter()
                if views is None and not o.force:
                    rc=lib.step_batch(sweep,ptr(actions),ptr(obs),ptr(contacts),int(not o.async_steps))
                else:
                    rc=0;render_s=0.
                    for frame in range(15):
                        rc+=lib.frame_batch(sweep,ptr(actions),ptr(obs),ptr(contacts),frame,ptr(arm),ptr(forces) if o.force else None)
                        if views:
                            start=time.perf_counter()
                            views.render(arm,obs[frame,:,:,:7])
                            render_s+=time.perf_counter()-start
                            if trial==-1:views.inspect(frame+1)
                wall=time.perf_counter()-t;core=time.process_time()-user;wall1=time.time()
                if o.quiet:
                    after_cpu=other_cpu()
                    load=outside(before_cpu,after_cpu)
                    # Use outside process CPU activity only. No timing or throughput threshold.
                    ready=load<=.75
                assert rc==0 and contacts.min()>0
                data=dict(trial=trial,n=n,workers=w,sec=wall,begin_unix=wall0,end_unix=wall1,throughput=n/wall,cpu_s=core,
                     contacts_min=int(contacts.min()),contacts_max=int(contacts.max()),
                     peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                     **validate(obs,com,ref))
                if o.force:
                    data['force_nonzero_frac']=float((np.linalg.norm(forces,axis=2)>.0005).mean())
                    data['total_contact_N']=float(np.linalg.norm(forces.sum(1),axis=1).mean())
                    assert data['force_nonzero_frac']>.90
                if views:
                    data.update(render_wall=render_s,rgb_images=n*60)
                    if trial>=0:views.verify_end()
                if o.quiet:
                    data['outside_cores']=load
                    if not ready:
                        excluded.append(data)
                        continue
                    background.append(load)
                if trial==-1:warm=data
                else:rows.append(data)
                trial+=1
            write(path,dict(n=n,engine='mujoco',version=mj.__version__,repeats=o.runs,workers=w,
                  quiet=o.quiet,excluded=excluded,background_cores=background,waiting_s=quiet_time,
                  heldout='003656',view=views.report() if views else None,force=o.force,synchronized=not o.async_steps,affinity=assigned.tolist(),warmup=warm,rows=rows))
            print('RESULT',n,w,round(statistics.median(r['throughput']for r in rows),3),'s/s',
                  data['pose_err'],data['vel_err'],round(data['peak_rss_mib']),'MiB',flush=True)
        finally:
            lib.close_batch(sweep);os.sched_setaffinity(0,limits)
            if views:views.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--runs',type=int,default=7)
    p.add_argument('--unpinned',action='store_true')
    p.add_argument('--async-steps',action='store_true')
    p.add_argument('--force',action='store_true')
    p.add_argument('--quiet',action='store_true',help='Only native physics, exclude intervals with >0.75 CPUs consumed outside the process')
    p.add_argument('--render',choices=['studio','fast','mj','draft'])
    p.add_argument('--render-workers',type=int,default=12)
    p.add_argument('counts',nargs='+',type=int)
    o=p.parse_args()
    assert not(o.quiet and o.render)
    with tempfile.TemporaryDirectory(dir=ROOT/'cache')as td:main(o,Path(td))

