"""Measure complete independent Env.step loops from the Sorbonne release, including CPU RGB."""
import argparse, csv, gc, hashlib, json, os, sys, time, statistics, traceback
import multiprocessing as mp
import subprocess
from pathlib import Path
import numpy as np
import psutil
from sorbonne import Config, Env
from sorbonne.paths import ROOT, RESULT, read
from sorbonne.model import RIG
from tests.benchmark import target, state
from pool import write, receive

def gpu_state():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    used,free,temp=map(int,s.strip().splitlines()[0].split(','))
    return dict(board_mib=used,free_mib=free,c=temp,host_free_mib=round(psutil.virtual_memory().available/2**20))
def sparse(img):return img[6::13,6::13,:]
def digest(img):return hashlib.sha256(sparse(img).tobytes()).hexdigest()[:20]
def verify(img,cam):
    w,h=RIG[cam]['size']
    assert isinstance(img,np.ndarray)and img.shape==(h,w,3)and img.dtype==np.uint8,(cam,img.shape,img.dtype)
    d=sparse(img)
    assert d.std()>8. and 8.<d.mean()<245.,(cam,d.mean(),d.std())
def verify_frames(frames):
    assert set(frames)==set(RIG)
    for k,img in frames.items():verify(img,k)

def worker(rank,pipe,sync,opts,n):
    import cv2
    cv2.setNumThreads(1)
    env=None
    try:
        start,actions=target()
        cfg=Config(engine=opts.engine,quality=opts.quality,seed=1209,chess=True,led=True)
        reference=Path(os.environ.get("SORBONNE_REFERENCE",RESULT))
        kpath=reference/'bench'/opts.engine
        ref=np.load((kpath/'off' if not opts.gpu else reference/'devices/freshgpu/off')/'trajectory.npy',allow_pickle=False)[3]
        if opts.wide:
            assert ROOT!=reference.parent and (ROOT/'wide.json').is_file()
            kpath=RESULT/'bench'/opts.engine
        assert all(RIG[k]['size']==([1280,800] if opts.wide else [640,480])for k in ('left','right'))
        refs={}
        for i in [1,8,15]:
            with np.load(kpath/opts.quality/'motion'/f'{i:02d}.npz',allow_pickle=False)as data:
                refs[i]={k:sparse(data[k]).astype(np.int16) for k in RIG}
        assert len(actions)==15 and ref.shape==(15,34,22)
        if opts.gpu:assert 'CreateEnableGPUDynamicsAttr(True)'in (ROOT/'sorbonne/physx.py').read_text()
        env=Env(cfg)
        proc=psutil.Process()
        # Cold creation and lane-specific readback proof are outside the timed section.
        o,info=env.reset(options=start)
        verify_frames(o['rgb'])
        offset=np.eye(4);offset[0,3]=.004+(rank+1)*.0004
        initial=sparse(o['rgb']['wrist']).astype('i2')
        test=env.step(dict(cameras={k:offset for k in RIG}))[0]['rgb']
        verify_frames(test)
        probe_delta=float(np.mean(abs(initial-sparse(test['wrist']))))
        assert probe_delta>1.
        probe={k:digest(test[k])for k in RIG}
        del test,initial,o,info
        children=[p.pid for p in proc.children(recursive=True) if p.name() not in ('resource_tracker','omni.telemetry.transmit')]
        pipe.send(('init',dict(pid=proc.pid,rank=rank,children=children,probe=probe,probe_delta=probe_delta)))
        for trial in range(-1,opts.runs):
            _,info=env.reset(options=start)
            for _ in range(4):env.step()
            gc.collect()
            samples=[]
            ready_ns=[]
            sync.wait(420)
            wall0=time.time()
            t0=time.perf_counter_ns()
            user=time.process_time_ns()
            for j,act in enumerate(actions):
                now=env.step(act)
                samples.append(now)
                if opts.sync:
                    ready_ns.append(time.perf_counter_ns())
                    if j!=14:sync.wait(420)
            t1=ready_ns[-1] if opts.sync else time.perf_counter_ns()
            wall1=time.time()
            core=time.process_time_ns()-user
            err=0.;v_err=0.;contact_min=999999;contact_max=0
            physics=acquire=rgb=0.;worst=0.
            frame_ids={cam:set()for cam in RIG}
            for j,out in enumerate(samples):
                obs,reward,term,limit,info=out
                assert obs['tick']==(5+j)*16 and obs['frame_id']==5+j and len(obs['rgb'])==4
                assert not (reward or term or limit) and info['contacts']
                assert info.get("physics_events",obs["tick"])==obs["tick"]
                pred=state(info)
                assert pred.shape==(34,22) and np.isfinite(pred).all()
                err=max(err,float(np.max(np.abs(pred[:,:16]-ref[j,:,:16]))))
                v_err=max(v_err,float(np.max(np.abs(pred[:,16:]-ref[j,:,16:]))))
                contact_min=min(contact_min,len(info["contacts"]))
                contact_max=max(contact_max,len(info["contacts"]))
                tm=info['timings_s'];physics+=tm['physics'];acquire+=tm['acquire'];rgb+=tm['rgb']
                for cam,img in obs['rgb'].items():
                    assert obs['frames'][cam]['tick']==obs['tick'] and not img.flags.writeable
                    verify(img,cam)
                    frame_ids[cam].add(digest(img))
                    if j+1 in refs:
                        score=float(np.mean(np.abs(sparse(img)-refs[j+1][cam])))
                        worst=max(worst,score)
                        if score>5.:
                            print('CHECK-RGB',n,rank,trial,j+1,cam,round(score,4),tuple(round(float(x),1) for x in img.mean((0,1))),flush=True)
                            if os.environ.get('SORBONNE_DIAGNOSTIC'):
                                dump=Path(os.environ['SORBONNE_DIAGNOSTIC'])
                                dump.mkdir(exist_ok=True,parents=True)
                                assert cv2.imwrite(str(dump/f'{opts.quality}-{rank}-{trial}-{j+1}-{cam}.png'),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
            assert err<2e-6 and v_err<2.e-5,(err,v_err)
            assert worst<10.,(opts.quality,worst)
            distinct={k:len(v)for k,v in frame_ids.items()}
            assert min(distinct.values())>=12,distinct
            rss=sum(p.memory_info().rss for p in (proc,*proc.children(recursive=True)) if p.is_running())/2**20
            pipe.send(('done',dict(start=t0,stop=t1,begin_unix=wall0,end_unix=wall1,cpu_ns=core,pose_err=err,vel_err=v_err,
                         min_contacts=contact_min,max_contacts=contact_max,rss_mib=rss,worst_sparse_mae=worst,
                         physics_s=physics,acquire_s=acquire,rgb_s=rgb,distinct=distinct,images=60,ready_ns=ready_ns)))
            del out,info,obs,samples,now,img
        env.close();env=None
        pipe.send(('closed',True))
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        finally:sync.abort()
        raise
    finally:
        if env:env.close()
        pipe.close()

def measure(n,opts):
    threads=opts.threads or max(1,min(6,32//n))
    os.environ.update(OMP_THREAD_LIMIT=str(threads),OMP_NUM_THREADS=str(threads),OMP_WAIT_POLICY='PASSIVE',
                      MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                      SORBONNE_KIT_PHYSICS_THREADS=str(8 if n>=6 else max(2,min(16,24//n))),SORBONNE_KIT_RENDER_THREADS=str(max(4,min(16,24//n))))
    ctx=mp.get_context('spawn')
    sync=ctx.Barrier(n+1);pipes=[];pool=[];rows=[]
    t=time.monotonic();before=gpu_state()
    gb_per_camera={'studio':550,'mj':330,'rtx-speed':5600}.get(opts.quality,560)
    gpu_per=gb_per_camera+(125 if opts.wide else 0)+(2900 if opts.engine=='isaac'else 0)
    host_per={'studio':1240,'mj':1830,'rtx-speed':6830}.get(opts.quality,1350)+(4200 if opts.engine=='isaac' and n>=6 else (5500 if opts.engine=='isaac'else 0))
    # At 24 simultaneous stock MJ renderers, 1208 MiB/workspace before
    # stepping plus up to 155 MiB of retained RGB. Keep 6.5 GiB system reserve.
    if opts.quality=='mj' and n==32 and not opts.wide:host_per=1520
    if opts.wide:host_per+=135
    if before['free_mib']<2000+gpu_per*n or before['host_free_mib']<6500+host_per*n:
        raise RuntimeError(f'not enough memory for {n} workers: {before}, {gpu_per}, {host_per}')
    try:
        slow=opts.engine=='isaac' and n>=6
        init=[]
        for rank in range(n):
            if slow:
                free=gpu_state()
                if free['free_mib']<gpu_per+1700 or free['host_free_mib']<host_per+5800:raise RuntimeError(('memory guard',rank,free))
            rp,wp=ctx.Pipe(duplex=False)
            p=ctx.Process(target=worker,args=(rank,wp,sync,opts,n))
            p.start();wp.close()
            pool.append(p);pipes.append(rp)
            if slow:init.append(receive(rp))
        if not slow:init=[receive(pipe)for pipe in pipes]
        assert len({r['pid']for r in init})==n
        assert all(len(set(r['probe'][cam]for r in init))==n for cam in RIG)
        ready=gpu_state()
        print('READY',n,ready,flush=True)
        for trial in range(-1,opts.runs):
            sync.wait(460)
            if opts.sync:
                # The parent participates in the other 14 observation barriers.
                # A worker may not start step j+1 before all RGB from j exist.
                for _ in range(14):sync.wait(460)
            results=[receive(pipe)for pipe in pipes]
            a=min(r['start']for r in results); b=max(r['stop']for r in results)
            assert b>a
            d=dict(trial=trial,n=n,workers=n,sec=(b-a)*1.e-9,throughput=n*1.e9/(b-a),
                begin_unix=min(r['begin_unix']for r in results),end_unix=max(r['end_unix']for r in results),
                start_skew_ms=(max(r['start']for r in results)-a)/1.e6,
                min_contacts=min(r['min_contacts']for r in results),
                max_contacts=max(r['max_contacts']for r in results),
                pose_err=max(r['pose_err']for r in results),vel_err=max(r['vel_err']for r in results),
                images=sum(r['images']for r in results),
                worst_sparse_mae=max(r['worst_sparse_mae']for r in results),
                min_distinct=min(min(r['distinct'].values()) for r in results),
                rss_mib=sum(r['rss_mib']for r in results),
                worker_wall=[(r['stop']-r['start'])*1.e-9 for r in results],
                **{k:statistics.mean(r[k]for r in results)for k in ['physics_s','acquire_s','rgb_s']})
            if opts.sync:
                times=np.array([r['ready_ns']for r in results],np.int64)
                assert times.shape==(n,15)
                assert np.all(times.min(0)[1:]>times.max(0)[:-1])
                elapsed=np.diff(np.r_[a,times.max(0)])
                assert np.all(elapsed>0) and sum(map(int,elapsed))==b-a
                d.update(step_ns=elapsed.tolist(),ready_ns=(times-a).tolist())
            if trial==-1:warmup=d
            else:rows.append(d)
            print('TRIAL',n,trial,round(d['throughput'],3),'s/s',d['images'],'images',flush=True)
        assert all(receive(pipe) for pipe in pipes)
        for p in pool:
            p.join(100)
            assert p.exitcode==0
        return dict(n=n,engine=opts.engine,gpu=opts.gpu,quality=opts.quality,workers=n,threads=threads,
           synchronized=opts.sync,episode_s=1,scene='003656',release_root=str(ROOT),repeats=opts.runs,
           wide=opts.wide,sizes={k:v['size']for k,v in RIG.items()},frame_bytes=sum(v['size'][0]*v['size'][1]*3 for v in RIG.values()),
           warmup=warmup,rows=rows,init=init,closed=True,total_wall_s=time.monotonic()-t,
           memory=[before,ready,gpu_state()])
    finally:
        sync.abort()
        for p in pool:
            p.join(60)
            if p.is_alive():p.terminate();p.join(8)
        for p in pipes:p.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--engine',choices=['mujoco','isaac'],default='mujoco')
    p.add_argument('--quality',default='studio')
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--wide',action='store_true')
    p.add_argument('--threads',type=int,default=0)
    p.add_argument('--sync',action='store_true')
    p.add_argument('--runs',type=int,default=5)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('counts',nargs='+',type=int)
    o=p.parse_args()
    o.out.mkdir(exist_ok=True,parents=True)
    for n in o.counts:
        path=o.out/f'{n}.json'
        if path.exists():continue
        print("RUN",n,o.quality,flush=True)
        data=measure(n,o);write(path,data)
        print("RESULT",n,o.quality,round(statistics.median(d['throughput']for d in data['rows']),3),
              "s/s",round(data['total_wall_s'],2),'wall_s',round(data['rows'][-1]['rss_mib']),'MiB',flush=True)

