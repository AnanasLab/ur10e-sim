"""Synchronized extension of the independent processes benchmark (15 RGB barriers/s)."""
from pathlib import Path
import time,os,sys,subprocess,argparse,statistics,json

# The initial grid was extended around the observed real-time limit. Original rate
# test has only a starting barrier, each worker is free to get ahead.
COUNTS={
    'wide-studio':[1,2,3,4,5,6,8,10,12],
    'live-studio':[4,5,6,7,8],
    'wide-mj':[4,6,7,8,9,10,11,12,13,14,15,16],
    'wide-isaac':[1,2,3,4,5,6],
    'wide-isgpu':[1,2,3,4],
    'wide-rtx':[1],
}
CODE=Path(__file__).resolve().parent
def run(args):
    import fcntl
    from run import CASES
    from revisit import Clock,condition,save
    root=args.root.resolve()
    out=args.out.resolve()
    work=args.work.resolve()
    exe=root/'.venv/bin/python'
    out.mkdir(exist_ok=True,parents=True)
    note=work/'cadence-samples'
    note.mkdir(exist_ok=True,parents=True)
    lock=(root/'cache/perf.lock').open('a')
    print('Waiting for exclusive access',flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX)
    clock=Clock()
    deadline=time.monotonic()+3600*args.hours
    env=dict(os.environ,PYTHONPATH=str(root),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PRIVACY_CONSENT='N')
    for key in ['SORBONNE_REFERENCE','SORBONNE_KIT_RENDER_THREADS','SORBONNE_KIT_PHYSICS_THREADS','OMP_THREAD_LIMIT','OMP_WAIT_POLICY','PYTHONOPTIMIZE']:env.pop(key,None)
    full=work/'wide-env'
    gpu=work/'wide-gpu'
    subprocess.run([exe,CODE/'wide_profile.py',full],cwd=root,env=env,check=True)
    for name in (args.series or COUNTS):
        options=CASES[name][2].split()
        assert CASES[name][1]=='images'
        engine=options[options.index('--engine')+1]
        quality=options[options.index('--quality')+1]
        e=env.copy()
        dest=out/('cadence-'+name)
        dest.mkdir(exist_ok=True)
        if '--wide' in options:
            e.update(SORBONNE_REFERENCE=str(root/'results'),PYTHONPATH=str(full))
            reference=full/'results/bench'/engine/quality/'motion/15.npz'
            if not reference.is_file():
                clock.wait(deadline)
                subprocess.run([exe,CODE/'wide_check.py',engine,quality,'--out',note/('profile-'+name)],cwd=root,env=e,check=True)
            assert reference.is_file()
        if '--gpu'in options:
            if not gpu.exists():subprocess.run([exe,CODE/'gpu_copy.py',gpu],cwd=root,env=e,check=True)
            e.update(PYTHONPATH=str(gpu))
        counts=[n for n in COUNTS[name]if not (dest/(str(n)+'.json')).is_file()]
        while counts:
            t=note/f'{name}-{time.time_ns()}'
            clock.wait(deadline)
            cmd=[exe,'-u',CODE/'images.py',*options,'--runs','5','--sync','--out',t,*map(str,counts)]
            log=t.with_suffix('.log')
            print('Start',name,counts,log,flush=True)
            data=[]
            with log.open('w')as f:
                p=subprocess.Popen(cmd,cwd=root,env=e,stdout=f,stderr=subprocess.STDOUT)
                while p.poll()is None:
                    time.sleep(.55)
                    data.append(clock.sample())
                rc=p.wait()
            pending=[]
            for n in counts:
                file=t/f'{n}.json'
                if not file.is_file():
                    raise RuntimeError(f'{log} status {rc}\n'+log.read_text()[-600:])
                raw=json.loads(file.read_bytes())
                load=condition(raw,data)
                if not load or not load['qualified']:
                    print('External load, repeat',name,n,load,flush=True)
                    pending.append(n)
                    continue
                assert len(raw['rows'])==5 and raw['synchronized']
                raw['external_load']=load
                raw['load_trace']=[a for a in data if a[1]>=raw['rows'][0]['begin_unix'] and a[0]<=raw['rows'][-1]['end_unix']]
                save(dest/file.name,raw)
                steps=[x/1e6 for r in raw['rows']for x in r['step_ns']]
                assert len(steps)==75
                print('Observed',name,n,round(statistics.median(steps),3),'p95',round(statistics.quantiles(steps,n=100,method='inclusive')[94],3),
                    'ok',sum(x<=1000/15 for x in steps),'of 75',flush=True)
            if rc:raise RuntimeError('See '+str(log))
            counts=pending
    lock.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--series',nargs='+',choices=COUNTS)
    p.add_argument('--hours',type=float,default=3.)
    run(p.parse_args())

