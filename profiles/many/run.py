#!/usr/bin/env python3
"""Replay measured Sorbonne configurations or rebuild the report from saved results.

Run from the installed project or pass --root. This program never updates sorbonne/.
Examples:
    python3 run.py --list
    python3 run.py --suite smoke
    python3 run.py --series gpstudio nativestudio --counts 8 32
    python3 run.py --suite all
    python3 run.py --audit raw --out /tmp/sorbonne-audit
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
from pathlib import Path
import shlex
import subprocess
import sys
import time

CODE=Path(__file__).resolve().parent
SCALE=[1,2,4,6,8,12,16,24,32,36,40,44,48,52,56,60,64,96,128,192,256,384,512,768,1024,1536,2048]
KIN=[1,2,4,6,8,12,16,24,32,48,64]
LIVE=[1,2,4,6,8]
STUDIO=[1,2,4,8,12,16,24,32]
PACK=STUDIO+[48,64,128]
GP='gpu --route proxy --env-ids --px-threads 8 --fresh --force'
CP='cpu --route proxy --px-threads 0 --fresh --force'
HOST='--route host --px-threads 0 --fresh'
RGB=' --render studio --workers 12'
# Name, suite, script, command options, environment counts, repeated one-second blocks.
CASES={
    'mj':('api','pool','--pin', [1,2,4,8,12,16,24,32,48,64,96,128,192,256,512,1024],5),
    'kit-cpu':('api','pool','--engine isaac',LIVE,5),
    'kit-gpu':('api','pool','--engine isaac --gpu',LIVE,5),
    'live-studio':('rgb','images','--engine mujoco --quality studio',STUDIO,5),
    'live-isaac':('rgb','images','--engine isaac --quality studio',LIVE,5),
    'live-isgpu':('rgb','images','--engine isaac --gpu --quality studio',LIVE,5),
    'live-mj':('rgb','images','--engine mujoco --quality mj',[1,2,4,8,12,16,24,32],5),
    'live-rtx':('rgb','images','--engine isaac --quality rtx-speed',[1,2,3],5),
    'live-rtxgpu':('rgb','images','--engine isaac --gpu --quality rtx-speed',[1,2,3],5),
    'wide-studio':('fullrgb','images','--engine mujoco --quality studio --wide',STUDIO,5),
    'wide-isaac':('fullrgb','images','--engine isaac --quality studio --wide',[1,2,4,6],5),
    'wide-isgpu':('fullrgb','images','--engine isaac --quality studio --wide --gpu',[1,2,4,6],5),
    'wide-mj':('fullrgb','images','--engine mujoco --quality mj --wide',[1,2,4,8,12,16],5),
    'wide-rtx':('fullrgb','images','--engine isaac --quality rtx-speed --wide',[1,2,3],5),
    'wide-rtxgpu':('fullrgb','images','--engine isaac --quality rtx-speed --wide --gpu',[1,2,3],5),
    'wide-gpstudio':('fullbatch','batch',GP+RGB,PACK,5),
    'wide-nativestudio':('fullbatch','native','--force --render studio --render-workers 12',PACK,5),
    'hostcpu':('kin','batch','cpu '+HOST,KIN,5),
    'hostgpu':('kin','batch','gpu '+HOST,KIN,5),
    'hostcpu8':('kin','batch','cpu --route host --px-threads 8 --fresh',[1,4,8,16,32,64],5),
    'hostcpu16':('kin','batch','cpu --route host --px-threads 16 --fresh',[1,4,8,16,32,64],5),
    'hoststudio-cpu':('kinrgb','batch','cpu '+HOST+RGB,KIN,5),
    'hoststudio-gpu':('kinrgb','batch','gpu '+HOST+RGB,KIN,5),
    'gp':('batch','batch',GP,SCALE,7),
    'cp':('batch','batch',CP,KIN,5),
    'native-f':('batch','native','--force',SCALE,7),
    'native-q':('repeat','native','--force',SCALE[:-4],7),
    'native-clean':('repeat','native','--force --quiet',SCALE,7),
    'moving':('impact','batch',GP+' --active',[1,16,64,256,1024],5),
    'cpu-drop':('impact','batch',CP+' --active',[1,16,64],5),
    'gpstudio':('batchrgb','batch',GP+RGB,PACK,5),
    'cpstudio':('batchrgb','batch',CP+RGB,PACK,5),
    'nativestudio':('batchrgb','native','--force --render studio --render-workers 12',PACK,5),
}
PUSH={
    'pushCPU2':('cpu --route host',4),
    'pushGPUhost':('gpu --route host',4),
    'pushProxC2':('cpu --route proxy',4),
    'pushProxG2':('gpu --route proxy --env-ids',4),
    'pushProxG64':('gpu --route proxy --env-ids --px-threads 8',64),
    # These are negative controls. Never use pose or posevel for performance results.
    'pushGPU0':('gpu --route pose --env-ids',4),
    'pushGPU1':('gpu --route posevel --env-ids',4),
}
SMOKE=['live-studio','live-isgpu','mj','gp','native-f','nativestudio','gpstudio']
SUITES=['all','smoke','check']+sorted({v[0]for v in CASES.values()})

def tabulate(raw, out, complete):
    pub=out/'parallel'
    pub.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,CODE/'tabulate.py',raw,pub],check=True)
    setup=raw/'setup/record.json'
    if setup.exists():shutil.copyfile(setup,pub/'setup.json')
    for f in ['retested.csv','setup/endpoints.csv']:
        if (raw/f).is_file():shutil.copyfile(raw/f,pub/Path(f).name)
    checks=[sys.executable,CODE/'checks.py',raw,pub]
    if complete:checks+=['--complete']
    subprocess.run(checks,check=True)
    for name,dest in [('mujoco-studio',''),('mujoco-mj','mj'),('isaac-rtx-speed','rtx')]:
        sample=raw/('profile-'+name)
        if not ((sample/'record.json').is_file() and (sample/'left-wide.png').is_file()):continue
        s=pub/'sides'/dest
        s.mkdir(exist_ok=True,parents=True)
        for f in ('record.json','left-standard.png','left-wide.png','right-standard.png','right-wide.png'):
            if (sample/f).resolve()!=(s/f).resolve():shutil.copyfile(sample/f,s/f)
    for folder in ['real-full','real-mj','real-rtx-speed','real-cycles','cycles-mujoco','cycles-isaac','lens-studio','lens-mj','lens-rtx-speed','lens-cycles']:
        for f in (raw/folder).glob('*'):
            if f.suffix in ('.png','.jpg','.webp','.json'):
                target=pub/'sides'/folder/f.name
                target.parent.mkdir(exist_ok=True,parents=True)
                if target.resolve()!=f.resolve():shutil.copyfile(f,target)
    subprocess.run([sys.executable,CODE/'notes.py',raw,pub],check=True)
    subprocess.run([sys.executable,CODE/'build.py',pub],check=True)
    print('Report',out/'Parallel.html',flush=True)

def verify_distribution(raw):
    base=raw.parent
    seal=base/'SHA256SUMS'
    if raw.name!='raw'or not seal.is_file()or not (base/'code/run.py').is_file():return
    paths=set()
    for line in seal.read_text().splitlines():
        want,name=line.split('  ',1)
        rel=Path(name)
        assert not rel.is_absolute()and rel.parts[0]in ('code','raw','README.md')and '..'not in rel.parts
        path=(base/rel).resolve()
        assert path.is_relative_to(base)and name not in paths
        assert path.is_file()and hashlib.sha256(path.read_bytes()).hexdigest()==want,name
        paths.add(name)
    assert 'raw/setup/record.json'in paths and 'code/run.py'in paths and 'README.md'in paths
    print('Checked distribution hashes',len(paths))

def execute(args):
    root=args.root.expanduser().resolve()
    exe=root/'.venv/bin/python'
    isaac=Path(os.environ.get('SORBONNE_ISAAC_PYTHON',
          str(Path.home()/'.local/opt/isaac-sim-6.2.0/app/python.sh'))).expanduser().resolve()
    out=(args.out if args.out else root/'results'/('parallel-repeat-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))).resolve()
    if args.audit:
        if args.complete:verify_distribution(args.audit.resolve())
        tabulate(args.audit.resolve(),out,args.complete)
        return
    import fcntl
    assert (root/'sorbonne/physx.py').is_file() and exe.is_file(),f'Expected installed Sorbonne project in {root}'
    assert (root/'results/cases/003656/case.json').is_file(),'The original reference data are required.'
    if args.counts and not args.series:raise SystemExit('Specify --series with --counts')
    if args.counts and (any(n<=0 for n in args.counts) or len(set(args.counts))!=len(args.counts)):raise SystemExit('Counts must be unique and positive')
    if args.repeats is not None and (args.repeats<3 or args.repeats%2!=1):raise SystemExit('Use an odd number of repeats, at least 3')
    which=args.series or (SMOKE if args.suite=='smoke' else [n for n,(s,*_) in CASES.items() if args.suite in (s,'all')])
    do_push=not args.series and args.suite in ['all','check']
    for name in which:
        if args.counts and any(n not in CASES[name][3]for n in args.counts):
            raise SystemExit(f'Choose a recorded size for {name} with --list or invoke its script directly.')
    if out.exists():raise SystemExit(f'Choose a new directory. Already exists: {out}')
    raw=out/'raw'
    logs=out/'logs'
    logs.mkdir(parents=True)
    raw.mkdir()
    lock=(root/'cache/perf.lock').open('a')
    print('Waiting for exclusive access to',lock.name,flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX)
    env=os.environ.copy()
    env.update(PYTHONPATH=str(root),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PRIVACY_CONSENT='N')
    env.pop('PYTHONOPTIMIZE',None)
    env.pop('SORBONNE_REFERENCE',None)
    for k in ('SORBONNE_KIT_RENDER_THREADS','SORBONNE_KIT_PHYSICS_THREADS','OMP_THREAD_LIMIT','OMP_WAIT_POLICY'):
        env.pop(k,None)
    if args.suite=='all' and not args.series:
        subprocess.run([exe,CODE/'records.py',raw/'setup'],cwd=root,env=env,check=True)
    def launch(name,script,options,counts,repeats):
        e=env.copy()
        opts=options.split()
        wide=name.startswith('wide-')
        if wide:
            folder=out/'wide-env'
            subprocess.run([exe,CODE/'wide_profile.py',folder],cwd=root,env=e,check=True)
            e.update(SORBONNE_REFERENCE=str(root/'results'),PYTHONPATH=str(folder),SORBONNE_VENV=str(root/'.venv'))
            engine=opts[opts.index('--engine')+1] if '--engine'in opts else ('mujoco'if script=='native' else 'isaac')
            quality=opts[opts.index('--quality')+1]if '--quality'in opts else 'studio'
            sub=raw/f'profile-{engine}-{quality}'
            if not (sub/'record.json').is_file():
                subprocess.run([exe,CODE/'wide_check.py',engine,quality,'--out',sub],cwd=root,env=e,check=True)
        if '--gpu' in opts:
            gpu_copy=out/('wide-gpu'if wide else 'gpu-env')
            if not gpu_copy.exists():
                subprocess.run([exe,CODE/'gpu_copy.py',gpu_copy],cwd=root,env=e,check=True)
            e.update(SORBONNE_REFERENCE=str(root/'results'),PYTHONPATH=str(gpu_copy))
        if script=='pool' and 'isaac' in opts:
            many=max(counts)>4
            threads='8'if many else '4'
            e['SORBONNE_KIT_PHYSICS_THREADS']=threads
            opts+=['--workers',threads]
            if many:opts+=['--serial']
        if script=='batch':
            cmd=[isaac,CODE/'batch.py',opts[0],*counts,*opts[1:]]
        else:
            cmd=[exe,'-u',CODE/(script+'.py'),*opts,*counts]
        cmd+=[
            '--out',raw/name,'--runs',repeats]
        cmd=list(map(str,cmd))
        log=logs/f'{name}-{counts[0]}.log'
        print('Running',name,counts,'log',log,flush=True)
        started=time.monotonic()
        with log.open('w')as f:
            print(shlex.join(cmd),file=f,flush=True)
            res=subprocess.run(cmd,cwd=root,env=e,stdout=f,stderr=subprocess.STDOUT)
        output=log.read_text(errors='replace')
        if res.returncode or (script=='batch' and 'BATCH DONE 0' not in output.splitlines()):
            raise RuntimeError(f'{log}\n{output[-1200:]}')
        for n in counts:
            key=('push-' if '--push' in opts else '')+str(n)
            r=json.loads((raw/name/(key+'.json')).read_bytes())
            assert r['n']==n and (len(r['results'])==9 if '--push' in opts else len(r['rows'])==repeats)
        print('Completed',name,round(time.monotonic()-started,2),'s',flush=True)
    if do_push:
        for name,(opts,n)in PUSH.items():launch(name,'batch',opts+' --push',[n],1)
        if args.suite=='check':
            subprocess.run([sys.executable,CODE/'checks.py',raw,out/'parallel'],check=True)
            return
    for name in which:
        suite,script,opts,counts,repeats=CASES[name]
        if args.suite=='smoke' and not args.series:counts,repeats=[2],3
        counts=args.counts or counts
        repeats=args.repeats or repeats
        pivot={'gp':256,'native-f':512,'kit-cpu':4,'kit-gpu':4,
               'gpstudio':32,'nativestudio':32,'mj':256,'live-mj':16,'live-isaac':4}.get(name)
        groups=[counts] if not pivot else [[n for n in counts if n<=pivot],[n for n in counts if n>pivot]]
        if name=='live-mj':groups=[groups[0]]+[[n] for n in groups[1]]
        for group in groups:
            if group:launch(name,script,opts,group,repeats)
    tabulate(raw,out,not args.series and args.suite=='all' and not args.repeats)
    fcntl.flock(lock,fcntl.LOCK_UN)
    lock.close()

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root',type=Path,default=Path.cwd())
    a.add_argument('--out',type=Path)
    a.add_argument('--list',action='store_true')
    a.add_argument('--audit',type=Path,help='Recheck saved data without running the simulators')
    a.add_argument('--complete',action='store_true',help='Require every published trial and contact case in an audit')
    a.add_argument('--suite',choices=SUITES,default='smoke')
    a.add_argument('--series',nargs='+',choices=list(CASES))
    a.add_argument('--counts',nargs='+',type=int)
    a.add_argument('--repeats',type=int)
    args=a.parse_args()
    if args.list:
        for name,(suite,script,options,counts,runs)in CASES.items():
            print(f'{name:17s} {suite:10s} {runs} repeats   '+','.join(map(str,counts)))
    else:
        if not __debug__:raise SystemExit('Assertions are required. Disable Python -O.')
        execute(args)

