"""Run a paired readback test for both D455 resolutions. Never modify the installed sources."""
import argparse,fcntl,os,shutil,subprocess,sys,time
from pathlib import Path
from sorbonne.paths import ROOT
from wide_profile import create,read,save

def prepare(stage,full):
    if full:create(stage)
    else:
        stage.mkdir(parents=True,exist_ok=False)
        for directory in ('cache','logs','results'):
            (stage/directory).mkdir()
        for directory in ('sorbonne','tests','tools'):
            shutil.copytree(ROOT/directory,stage/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for name in ('artifacts','source','configs','results/cases','results/motion'):
            (stage/name).symlink_to(ROOT/name)
    source=stage/'sorbonne/rtx.py'
    assert source.resolve()==source and source.read_bytes()==(ROOT/'sorbonne/rtx.py').read_bytes()
    with source.open('a')as f:
        f.write('\nfrom tools.compare_endpoint import install as _install_endpoints\n_install_endpoints()\n')

def add_clock(stage):
    # Observe the wall-clock interval around each block without touching
    # perf_counter or the actions, capture or synchronization inside it.
    where = stage/'tools/compare_endpoint.py'
    s=where.read_text()
    assert where.resolve()==where and s==(ROOT/'tools/compare_endpoint.py').read_text()
    for before,after in [
        ('import sys\n','import sys\nimport time\n'),
        ('                        start = now()\n                        for cmd in commands:', '                        begin_unix = time.time()\n                        start = now()\n                        for cmd in commands:'),
        ('wall = (now() - start) * 1.0e-6\n','wall = (now() - start) * 1.0e-6\n                        end_unix = time.time()\n'),
        ('wall_ms=wall, **error','wall_ms=wall, begin_unix=begin_unix, end_unix=end_unix, **error')]:
        assert s.count(before)==1, before
        s=s.replace(before,after)
    compile(s,str(where),'exec')
    where.write_text(s)

def observed_run(cmd,stage,env,dest,hours):
    from revisit import Clock,condition
    clock=Clock()
    deadline=time.monotonic()+3600*hours
    for attempt in range(1,151):
        clock.wait(deadline)
        log=[]
        print('Recording background load for',dest.name,'attempt',attempt,flush=True)
        with subprocess.Popen(cmd,cwd=stage,env=env)as p:
            while p.poll()is None:
                time.sleep(.45)
                log.append(clock.sample())
            code=p.wait()
        if code:raise subprocess.CalledProcessError(code,cmd)
        data=read(dest/'comparison.json')
        result=condition(dict(rows=data['blocks']),log)
        print('External load',result,flush=True)
        a,b=data['blocks'][0]['begin_unix'],data['blocks'][-1]['end_unix']
        data.update(external_load=result,attempt=attempt,load_trace=[r for r in log if r[0]<=b and r[1]>=a])
        if result and result['qualified']:return data
        failed=dest/'rejected'/str(time.time_ns())
        failed.mkdir(parents=True)
        for key in ['times.csv','endpoints.csv']:
            shutil.copyfile(dest/key,failed/key)
        save(failed/'comparison.json',data)
    raise RuntimeError('No available window with low external load')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--controlled',action='store_true',help='Measure background occupancy and require undisturbed blocks.')
    parser.add_argument('--hours',type=float,default=3.)
    opt=parser.parse_args()
    out=opt.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    with (ROOT/'cache/perf.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for full in (False,True):
            name=('receiver-clean-'if opt.controlled else 'receiver-')+('1280'if full else '640')
            dest=out/name
            if (dest/'record.json').is_file():continue
            import tempfile
            with tempfile.TemporaryDirectory(prefix=name+'-',dir=ROOT/'cache')as t:
                stage=Path(t)/'run'
                prepare(stage,full)
                env=dict(os.environ,PYTHONPATH=str(stage),OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PRIVACY_CONSENT='N')
                for k in ['SORBONNE_REFERENCE','SORBONNE_KIT_RENDER_THREADS','SORBONNE_KIT_PHYSICS_THREADS','PYTHONOPTIMIZE']:
                    env.pop(k,None)
                cmd=[sys.executable,'-u','-m','tools.compare_endpoint',str(dest),'rtx-speed']
                print(name,'paired test',flush=True)
                if opt.controlled:
                    add_clock(stage)
                    data=observed_run(cmd,stage,env,dest,opt.hours)
                else:
                    subprocess.run(cmd,cwd=stage,env=env,check=True)
                    data=read(dest/'comparison.json')
                assert len(data['checks'])==96 and len(data['blocks'])==24
                data.update(side_size=([1280,800]if full else [640,480]),engine='isaac',physics='cpu')
                data['steps']=[]
                import csv
                with (dest/'times.csv').open(encoding='utf-8-sig',newline='')as f:
                    for row in csv.DictReader(f):
                        data['steps'].append({k:v if k in ['kind','endpoint']else int(v) if k in ['pair','frame']else float(v)for k,v in row.items()})
                assert len(data['steps'])==360
                save(dest/'record.json',data)

if __name__=='__main__':main()
