"""Independent, no-render Sorbonne workers. Run with the project's Python and PYTHONPATH."""
import argparse, csv, gc, json, os, sys, time, statistics, traceback
import multiprocessing as mp
from pathlib import Path
import numpy as np
import psutil
from sorbonne import Config, Env
from sorbonne.paths import ROOT, RESULT, read
from tests.benchmark import target, state

def write(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    temp.replace(path)

def affinity():
    cores={}
    for c in sorted(os.sched_getaffinity(0)):
        folder=Path(f"/sys/devices/system/cpu/cpu{c}")
        k=(folder/"topology/thread_siblings_list").read_text().strip()
        cache=(folder/"cache/index3/shared_cpu_list")
        if k not in cores:cores[k]=[cache.read_text().strip() if cache.exists() else 'a',[]]
        cores[k][1].append(c)
    groups={}
    for name,l in cores.values():groups.setdefault(name,[]).append(l)
    order=[]
    for i in range(max(len(g) for g in groups.values())):
        for g in groups.values():
            if i<len(g):order.append(g[i])
    return [ls[j] for j in range(max(map(len,order))) for ls in order if j<len(ls)]

def process(rank,pipe,sync,opts,n,cpu):
    envs=[]
    try:
        # Keep one process per independent logical processor. All logical worlds
        # own a different state. No model time is charged for inter-episode reset.
        if cpu is not None: os.sched_setaffinity(0,[cpu])
        start,actions=target()
        cfg=Config(engine=opts.engine,quality='off',seed=1209,chess=True,led=True)
        reference=RESULT/'bench'/opts.engine/'off'/'trajectory.npy'
        if opts.gpu:reference=RESULT/'devices/freshgpu/off/trajectory.npy'
        ref=np.load(reference,allow_pickle=False)[3]
        assert len(actions)==15 and ref.shape==(15,34,22)
        envs=[Env(cfg)for _ in range(n)]
        proc=psutil.Process()
        if opts.serial:
            for e in envs:e.reset(options=start)
        pipe.send(('init',os.getpid(),cpu))
        for trial in range(-1,opts.runs):
            for e in envs:
                _,info=e.reset(options=start)
                for _ in range(4):e.step()
            gc.collect()
            samples=[]
            sync.wait(420)
            wall0=time.time()
            t0=time.perf_counter_ns()
            user=time.process_time_ns()
            for j,act in enumerate(actions):
                now=[e.step(act) for e in envs]
                samples.append(now)
                if opts.sync and j!=14:sync.wait(420)
            t1=time.perf_counter_ns()
            wall1=time.time()
            core=time.process_time_ns()-user
            err=0.;v_err=0.;contact_min=999999;contact_max=0
            for j,row in enumerate(samples):
                for out in row:
                    obs,reward,term,limit,info=out
                    assert not obs["rgb"] and obs["tick"]==(5+j)*16 and obs["frame_id"]==5+j
                    assert not (reward or term or limit) and info["contacts"]
                    assert info.get("physics_events",obs["tick"])==obs["tick"]
                    pred=state(info)
                    assert pred.shape==(34,22) and np.isfinite(pred).all()
                    err=max(err,float(np.max(np.abs(pred[:,:16]-ref[j,:,:16]))))
                    v_err=max(v_err,float(np.max(np.abs(pred[:,16:]-ref[j,:,16:]))))
                    contact_min=min(contact_min,len(info["contacts"]))
                    contact_max=max(contact_max,len(info["contacts"]))
            assert err<2e-6 and v_err<2.e-5,(err,v_err)
            rss=sum(p.memory_info().rss for p in (proc,*proc.children(recursive=True)))/2**20
            pipe.send(('done',dict(n=n,start=t0,stop=t1,begin_unix=wall0,end_unix=wall1,cpu_ns=core,pose_err=err,vel_err=v_err,
                                   min_contacts=contact_min,max_contacts=contact_max,rss_mib=rss)))
            del out,info,obs,samples,now
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        finally:sync.abort()
        raise
    finally:
        for e in envs:e.close()
        pipe.close()

def receive(pipe):
    assert pipe.poll(490)
    label,payload,*_=pipe.recv()
    if label=='error':raise RuntimeError(payload)
    return payload

def measure(n,opts):
    allowed=affinity()
    w=min(n,len(allowed),opts.workers)
    ctx=mp.get_context('fork' if opts.engine=='mujoco' else 'spawn')
    sync=ctx.Barrier(w+1)
    pipes=[];pool=[];rows=[];pids=[]
    t=time.monotonic()
    try:
        for rank in range(w):
            rp,wp=ctx.Pipe(duplex=False)
            cpu=allowed[rank] if opts.pin else None
            p=ctx.Process(target=process,args=(rank,wp,sync,opts,1+(n-rank-1)//w,cpu))
            p.start();wp.close()
            pool.append(p);pipes.append(rp)
            if opts.serial:pids.append(receive(rp))
        if not opts.serial:pids=[receive(pipe)for pipe in pipes]
        for trial in range(-1,opts.runs):
            sync.wait(420)
            results=[receive(pipe)for pipe in pipes]
            a=min(r['start']for r in results); b=max(r['stop']for r in results)
            assert sum(r['n']for r in results)==n and b>a
            d=dict(trial=trial,n=n,workers=w,sec=(b-a)*1.e-9,throughput=n*1.e9/(b-a),
                begin_unix=min(r['begin_unix']for r in results),end_unix=max(r['end_unix']for r in results),
                start_skew_ms=(max(r['start']for r in results)-a)/1.e6,
                min_contacts=min(r['min_contacts']for r in results),
                max_contacts=max(r['max_contacts']for r in results),
                pose_err=max(r['pose_err']for r in results),vel_err=max(r['vel_err']for r in results),
                rss_mib=sum(r['rss_mib']for r in results),cpu_s=sum(r['cpu_ns']for r in results)*1.e-9)
            if trial==-1:warmup=d
            else:rows.append(d)
        for p in pool:
            p.join(100)
            assert p.exitcode==0
        return dict(n=n,engine=opts.engine,gpu=opts.gpu,workers=w,affinity=allowed[:w] if opts.pin else [],
           synchronized=opts.sync,episode_s=1,scene='003656',release_root=str(ROOT),repeats=opts.runs,
           warmup=warmup,rows=rows,pids=pids,closed=True,total_wall_s=time.monotonic()-t)
    finally:
        for p in pool:
            if p.is_alive():p.terminate()
            p.join(8)
        for p in pipes:p.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--engine',default='mujoco')
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--serial',action='store_true')
    p.add_argument('--pin',action='store_true')
    p.add_argument('--sync',action='store_true')
    p.add_argument('--runs',type=int,default=5)
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('counts',nargs='+',type=int)
    o=p.parse_args()
    o.out.mkdir(exist_ok=True,parents=True)
    print("order",affinity(),flush=True)
    for n in o.counts:
        path=o.out/f'{n}.json'
        if path.exists():continue
        print("RUN",n,flush=True)
        data=measure(n,o);write(path,data)
        print("RESULT",n,data['workers'],round(statistics.median(d['throughput']for d in data['rows']),3),
              "s/s",round(data['total_wall_s'],2),'wall_s',round(data['rows'][-1]['rss_mib']),'MiB',flush=True)

