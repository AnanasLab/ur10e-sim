"""Long synchronized episodes with full side cameras. See README for the protocol."""
from pathlib import Path
import argparse, json, statistics, time, sys, os, multiprocessing as mp, traceback
import subprocess

# Chosen from the short sweep. All repeats are retained, including any external load.
SELECT={'wide-studio':[4,5],'wide-mj':[8,9],'wide-isaac':[4],'wide-isgpu':[2]}
PREPARED={'prime-isaac':[4],'prime-isgpu':[2]}
STEPS=450
REPEATS=3
CODE=Path(__file__).resolve().parent

def play(ch,sync,opt,rank):
    try:
        import numpy as np
        import cv2
        import psutil
        from sorbonne import Config,Env
        from sorbonne.paths import ROOT
        from tests.benchmark import target,state
        from images import digest,verify_frames
        cv2.setNumThreads(1)
        assert (ROOT/'initial-collection.json').is_file()==(opt.key in PREPARED)
        assert ('CreateEnableGPUDynamicsAttr(True)'in (ROOT/'sorbonne/physx.py').read_text())==opt.gpu
        plan,commands=target()
        reference=Path(os.environ['SORBONNE_REFERENCE'])
        full=reference/('devices/freshgpu/off'if opt.gpu else 'bench/'+opt.engine+'/off')
        compare=np.load(full/'trajectory.npy',allow_pickle=False)[3]
        q0=dict(q=plan['q'],pre=plan['pre'])
        cycle=commands+list(reversed([q0]+commands[:-1]))
        assert len(cycle)==30
        proc=psutil.Process()
        def rss():
            return sum(p.memory_info().rss for p in (proc,*proc.children(recursive=True))if p.is_running())/2**20
        cfg=Config(engine=opt.engine,quality=opt.quality,led=True,chess=True,seed=1209)
        with Env(cfg)as env:
            obs,_=env.reset(options=plan)
            eye=np.eye(4);eye[0,3]=.004+(rank+1)*.0004
            probe=env.step(dict(cameras={k:eye for k in cfg.cameras}))[0]
            ch.send(('init',{k:digest(probe['rgb'][k])for k in cfg.cameras}))
            del obs,probe
            # One independent 15-action warm-up, followed by three 30 s episodes.
            for trial in range(-1,REPEATS):
                env.reset(options=plan)
                for _ in range(4):env.step()
                n=15 if trial<0 else STEPS
                ready=[];evidence=[];finger={k:set()for k in cfg.cameras}
                mem=rss()
                pose=vel=0.;smallest=10**9
                sync.wait(420)
                wall0=time.time()
                t0=time.perf_counter_ns()
                for j in range(n):
                    if j:sync.wait(420)
                    o,reward,end,limit,info=env.step(cycle[j%30])
                    ready.append(time.perf_counter_ns())
                    tick=(j+5)*16
                    assert not(reward or end or limit)
                    assert (o['tick'],o['frame_id'])==(tick,5+j) and abs(o['time_s']-tick/240.)<1e-10
                    assert info.get('physics_events',tick)==tick
                    assert len(o['rgb'])==4 and all(o['frames'][k]['tick']==tick and not img.flags.writeable for k,img in o['rgb'].items())
                    assert sum(b.nbytes for b in o['rgb'].values())==15129600
                    smallest=min(smallest,len(info['contacts']))
                    if j<15:
                        d=abs(state(info)-compare[j])
                        pose=max(pose,float(d[:,:16].max()));vel=max(vel,float(d[:,16:].max()))
                    if j<15 or j%15==14:
                        verify_frames(o['rgb'])
                        for k in cfg.cameras:finger[k].add(digest(o['rgb'][k]))
                    if j%15==14:
                        evidence.append(tick)
                        assert np.isfinite(state(info)).all()
                end_unix=time.time()
                assert smallest>0 and pose<2e-6 and vel<2e-5 and min(map(len,finger.values()))>=12
                ch.send(('done',dict(t0=t0,ready=ready,begin_unix=wall0,end_unix=end_unix,
                    min_contacts=smallest,pose_err=pose,vel_err=vel,rss_start_mib=mem,rss_end_mib=rss(),
                    ticks=evidence,distinct={k:len(v)for k,v in finger.items()})))
        ch.send(('closed',True))
    except BaseException:
        ch.send(('error',traceback.format_exc()))
        sync.abort()
        raise
    finally:
        ch.close()

def measure(opt):
    from images import gpu_state
    from pool import receive,write
    n=opt.n
    assert n in {**SELECT,**PREPARED}[opt.key] and n<=9
    threads=max(1,min(6,32//n))
    os.environ.update(OMP_THREAD_LIMIT=str(threads),OMP_NUM_THREADS=str(threads),OMP_WAIT_POLICY='PASSIVE',
                      SORBONNE_KIT_PHYSICS_THREADS=str(max(2,min(16,24//n))),SORBONNE_KIT_RENDER_THREADS=str(max(4,min(16,24//n))))
    before=gpu_state()
    reserve=(675,1375) if opt.quality=='studio' else (455,1965)
    assert before['free_mib']>2000+n*(reserve[0]+(2900 if opt.engine=='isaac'else 0)),before
    assert before['host_free_mib']>6500+n*(reserve[1]+(5500 if opt.engine=='isaac'else 0)),before
    ctx=mp.get_context('spawn')
    sync=ctx.Barrier(n+1);pool=[];pipes=[];rows=[]
    try:
        for i in range(n):
            a,b=ctx.Pipe(duplex=False)
            proc=ctx.Process(target=play,args=(b,sync,opt,i));proc.start();b.close()
            pool.append(proc);pipes.append(a)
        init=[receive(p)for p in pipes]
        assert all(len({x[k]for x in init})==n for k in init[0])
        for trial in range(-1,REPEATS):
            count=15 if trial<0 else STEPS
            for _ in range(count):sync.wait(460)
            result=[receive(p)for p in pipes]
            base=min(v['t0']for v in result)
            stops=list(zip(*(v['ready']for v in result)))
            assert len(stops)==count and all(min(y)>max(x)for x,y in zip(stops,stops[1:]))
            dt=[max(x)-last for last,x in zip([base]+list(map(max,stops)),stops)]
            sec=sum(dt)*1e-9
            row=dict(trial=trial,step_ns=dt,lanes=result,wall_s=sec,throughput=n*count/15/sec,
                begin_unix=min(a['begin_unix'] for a in result),end_unix=max(a['end_unix']for a in result))
            print(opt.key,n,trial,round(sec,3),'sec',sum(t*15<=1e9 for t in dt),'/',count,'max',round(max(dt)/1e6,1),flush=True)
            if trial<0:warmup=row
            else:rows.append(row)
        assert all(receive(p) for p in pipes)
        for p in pool:
            p.join(120);assert p.exitcode==0
        write(opt.dest,dict(engine=opt.engine,quality=opt.quality,gpu=opt.gpu,series=opt.key,n=n,
            frame_bytes=15129600,scene='003656',cycle_steps=30,closed=True,init=init,warmup=warmup,rows=rows))
    finally:
        sync.abort()
        for p in pool:
            p.join(60)
            if p.is_alive():p.terminate();p.join(8)
        for p in pipes:p.close()

def run(o):
    import fcntl
    from run import CASES
    from revisit import Clock,condition,save
    root=o.root.resolve();base=o.work.resolve()
    out=o.out.resolve()
    exe=root/'.venv/bin/python'
    stage=base/'continuous-trials'
    stage.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,PYTHONPATH=str(root),MUJOCO_GL='egl',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PRIVACY_CONSENT='N')
    for k in ['SORBONNE_PROFILE_STEPS','SORBONNE_REFERENCE','OMP_THREAD_LIMIT','OMP_WAIT_POLICY','PYTHONOPTIMIZE']:env.pop(k,None)
    with (root/'cache/perf.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        clock=Clock();deadline=time.monotonic()+3600*o.hours
        full=base/'wide-env'
        subprocess.run([exe,CODE/'wide_profile.py',full],cwd=root,env=env,check=True)
        selection=PREPARED if o.prime_kit else SELECT
        for key in selection:
            flags=CASES[key.replace('prime-','wide-')][2].split()
            sub=out/('steady-'+key)
            sub.mkdir(parents=True,exist_ok=True)
            local=dict(env,PYTHONPATH=str(full),SORBONNE_REFERENCE=str(root/'results'))
            if '--gpu'in flags:
                gpu=base/'wide-gpu'
                if not gpu.exists():subprocess.run([exe,CODE/'gpu_copy.py',gpu],cwd=root,env=local,check=True)
                local['PYTHONPATH']=str(gpu)
            if o.prime_kit:
                prepared=base/('steady-'+key)
                subprocess.run([exe,CODE/'prime.py',prepared],cwd=root,env=local,check=True)
                local['PYTHONPATH']=str(prepared)
            for n in selection[key]:
                original=sub/(str(n)+'.json')
                if not o.recheck and original.is_file():continue
                previous=original
                for attempt in range(1,4)if o.recheck else [0]:
                    target=original
                    if attempt:
                        source=json.loads(previous.read_bytes())
                        if all(r['load']['qualified'] for r in source['rows']):break
                        target=out/f'steady-recheck{attempt}-{key}'/original.name
                        target.parent.mkdir(exist_ok=True)
                        if target.is_file():
                            previous=target
                            continue
                        print('Additional measurement due to external load',attempt,key,n,flush=True)
                    clock.wait(deadline)
                    data=[];dest=stage/f'{key}-{n}.json'
                    cmd=[exe,'-u',__file__,'--key',key,'--dest',dest,'--n',str(n),*flags]
                    print('BEGIN',key,n,flush=True)
                    with subprocess.Popen(cmd,cwd=root,env=local)as p:
                        while p.poll()is None:
                            time.sleep(.5);data.append(clock.sample())
                        if p.wait():raise RuntimeError('Sweep stopped at '+key+' '+str(n))
                    d=json.loads(dest.read_bytes())
                    for r in d['rows']:
                        r['load']=condition(dict(rows=[r]),data)
                        assert r['load']
                        r['load_trace']=[v for v in data if v[1]>=r['begin_unix']and v[0]<=r['end_unix']]
                    if attempt:d.update(recheck=attempt,prior_file=previous.parent.name)
                    save(target,d)
                    previous=target
                    print('TIMING',key,n,round(statistics.median(r['throughput'] for r in d['rows']),2),
                          'external',[(round(r['load']['other_cores_max_block'],2),r['load']['other_compute_mib_max'])for r in d['rows']],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--work',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--hours',type=float,default=4.)
    p.add_argument('--engine')
    p.add_argument('--quality')
    p.add_argument('--wide',action='store_true')
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--n',type=int)
    p.add_argument('--dest',type=Path)
    p.add_argument('--prime-kit',action='store_true')
    p.add_argument('--recheck',action='store_true',help='Repeat only configurations with workload interference, keeping up to three additional batches.')
    p.add_argument('--key',choices={**SELECT,**PREPARED}.keys())
    a=p.parse_args()
    if a.key:measure(a)
    elif a.work and a.out:run(a)
    else:p.error('Need --work and --out')

