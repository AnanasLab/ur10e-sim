"""Repeat points exposed to unrelated work on the host.

On this server an idle, long-lived CUDA context occupies 1956 MiB. An extra
context from another simulation is a reason to run the point again. No measured
rate is considered when a run is selected. All raw attempts and workload logs
are retained. Caller should allow the first campaign to complete first.
"""
import argparse, csv, ctypes as C, json, os, sys, time, subprocess, hashlib, shutil
import statistics as stats
from pathlib import Path
import psutil
from run import CASES

CODE=Path(__file__).resolve().parent
LIMIT=2304
ALLOWED=.75
# Identified from job times / aggregate resource samples before per-block clocks
# were enabled. Include the whole affected sub-series where the boundary is unclear.
EARLY={
    'kit-gpu':[1,2,4],
    'kit-cpu':[8],
    'mj':[1024],
    'gp':[128,192],
    'cp':[16,24,32,48,64],
    'gpstudio':[48],
    'cpu-drop':[1,16,64],
    'hostcpu8':CASES['hostcpu8'][3],
    'hostcpu16':CASES['hostcpu16'][3],
}
RECENT=['wide-studio','wide-isaac','wide-isgpu','wide-mj','wide-rtx','wide-rtxgpu',
        'hoststudio-cpu','hoststudio-gpu','cpstudio','wide-gpstudio','wide-nativestudio','live-mj']
def load(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()if path.is_file()else None
def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    temp.replace(path)
def log(*a):print(time.strftime('%Y-%m-%d %H:%M:%S'),*a,flush=True)

class Proc(C.Structure):
    _fields_=[('pid',C.c_uint),('used',C.c_uint64),('instance',C.c_uint),('compute',C.c_uint)]

class Clock:
    def __init__(self):
        self.lib=C.CDLL('libnvidia-ml.so.1')
        assert self.lib.nvmlInit_v2()==0
        self.gpu=C.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(self.gpu))==0
        self.previous=None
        self.sample()
    def sample(self):
        parents={};ticks={}
        for proc in psutil.process_iter(['pid','ppid','cpu_times']):
            p=proc.info
            times=p['cpu_times']
            parents[p['pid']]=p['ppid']
            if times:ticks[p['pid']]=times.user+times.system
        me=os.getpid()
        def own(pid):
            for _ in range(20):
                if pid==me:return True
                pid=parents.get(pid)
                if not pid:break
            return False
        foreign={p:v for p,v in ticks.items() if not own(p)}
        count=C.c_uint(256)
        entries=(Proc*256)()
        assert self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.gpu,C.byref(count),entries)==0
        memory=sum(x.used for x in entries[:count.value] if not own(x.pid))//1048576
        now=time.time()
        prev=self.previous
        self.previous=now,foreign
        if prev is None:return
        cpu=sum(max(0,v-prev[1].get(pid,0))for pid,v in foreign.items())/max(.001,now-prev[0])
        return prev[0],now,cpu,memory
    def wait(self,end):
        streak=0;started=time.monotonic();self.sample()
        while streak<2:
            time.sleep(.85 if streak else 1.5)
            t0,t,cpu,mem=self.sample()
            if time.monotonic()>end:raise TimeoutError('No available measurement window')
            if cpu<=.50 and mem<=LIMIT:streak+=1
            else:
                streak=0
                time.sleep(3.)
        return time.monotonic()-started

def condition(rec,observations):
    cpu=[];mem=[]
    for r in rec['rows']:
        if 'begin_unix'not in r:return None
        a,b=r['begin_unix'],r['end_unix']
        chunk=[v for v in observations if v[1]>=a and v[0]<=b]
        if not chunk or (chunk[-1][1]<b-.02 or chunk[0][0]>a+.02):return None
        cpu.append(stats.mean(v[2]for v in chunk))
        mem.append(max(v[3]for v in chunk))
    return dict(other_cores_max_block=max(cpu),other_compute_mib_max=max(mem),
                qualified=max(cpu)<=ALLOWED and max(mem)<=LIMIT and min(mem)>=0)

def old_samples(files):
    merged={}
    for path in files:
        prev=None
        for line in csv.DictReader(path.open()):
            t=float(line['time'])
            if prev is not None and 0<t-prev<2.5:
                merged[t]=(prev,t,float(line['cpu_other']),float(line['gpu_other_compute_MiB']))
            prev=t
    return [merged[k]for k in sorted(merged)]

def execute(args):
    raw=args.raw.resolve()
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    records=out/'selection.json'
    chosen=out/'accepted'
    chosen.mkdir(exist_ok=True)
    history=old_samples(args.trace)
    plan={}
    if args.series:
        for name in args.series:plan[name]=args.counts or CASES[name][3]
    else:
        for name in RECENT:
            for n in CASES[name][3]:
                if name=='live-mj'and n!=32:continue
                f=raw/name/f'{n}.json'
                check=condition(load(f),history) if f.is_file() else None
                if not check or not check['qualified']:plan.setdefault(name,[]).append(n)
        plan.update(EARLY)
    prior=load(records)if records.exists()else dict(policy={'max_other_cores':ALLOWED,'max_other_compute_mib':LIMIT},attempts=[],first={})
    for k in RECENT+list(EARLY):
        for n in CASES[k][3]:
            f=raw/k/f'{n}.json'
            if not f.exists():continue
            val=condition(load(f),history)
            if val:prior['first'][k+'/'+f.name]=val
    save(records,prior)
    log('Points scheduled',plan)
    clock=Clock()
    deadline=time.monotonic()+3600*args.hours
    pending=[(s,ns)for s,ns in plan.items()]
    failures={}
    while pending:
        name,counts=pending.pop(0)
        counts=[n for n in counts if not(chosen/name/f'{n}.json').exists()]
        if not counts:continue
        if time.monotonic()>deadline:raise TimeoutError(('Not measured',pending))
        od=out/f'{name}-{time.time_ns()}'
        log('Waiting for idle host',name,counts)
        waited=clock.wait(deadline)
        log('Starting',name,counts,'after',round(waited,2),'s')
        command=[sys.executable,'-u',CODE/'run.py','--root',args.root.resolve(),'--out',od,'--series',name,'--counts',*map(str,counts)]
        logname=od.with_suffix('.log')
        obs=[]
        with logname.open('w')as f:
            p=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
            while p.poll()is None:
                time.sleep(.9)
                obs.append(clock.sample())
            code=p.wait()
        with od.with_suffix('.csv').open('w',newline='')as f:
            csv.writer(f).writerows(obs)
        redo=[]
        for n in counts:
            rel=Path(name)/f'{n}.json'
            file=od/'raw'/rel
            q=condition(load(file),obs)if file.is_file()else None
            ok=bool(q and q['qualified'])
            prior['attempts'].append(dict(key=str(rel),file=str(file.relative_to(out)),load=q,
                selected=ok,sha256=sha(file),first_sha256=sha(raw/rel),returncode=code))
            if ok:
                dest=chosen/rel
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(file,dest.with_suffix('.tmp'))
                dest.with_suffix('.tmp').replace(dest)
                if name.startswith('wide-'):
                    for ref in (od/'raw').glob('profile-*/record.json'):
                        target=chosen/ref.parent.name
                        target.mkdir(exist_ok=True)
                        if not (raw/ref.parent.name/'record.json').is_file():shutil.copyfile(ref,target/'record.json')
            elif file.is_file()or failures.get((name,n),0)<1:
                if not file.is_file():failures[name,n]=failures.get((name,n),0)+1
                redo.append(n)
            else:log('Failed twice',name,n,logname)
        save(records,prior)
        log('Finished',name,counts,'process status',code,'repeat',redo)
        if redo:pending.append((name,redo))
    missing=[(k,n)for k,ns in plan.items()for n in ns if not(chosen/k/f'{n}.json').is_file()]
    log('Incomplete',missing)
    if missing:sys.exit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--trace',type=Path,nargs='+',default=[])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--series',nargs='+',choices=CASES)
    p.add_argument('--counts',nargs='+',type=int)
    p.add_argument('--hours',type=float,default=6)
    execute(p.parse_args())

