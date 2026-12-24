"""Record only aggregate outside load and VRAM while this benchmark queue runs."""
import csv, ctypes as C,os,sys,time
from pathlib import Path
import psutil

root=Path.cwd()
staging=root/'cache/parallel-20261212'
lib=C.CDLL('libnvidia-ml.so.1')
assert lib.nvmlInit_v2()==0
gpu=C.c_void_p()
assert lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(gpu))==0

class Util(C.Structure):
    _fields_=[('gpu',C.c_uint),('memory',C.c_uint)]
class Mem(C.Structure):
    _fields_=[('all',C.c_uint64),('free',C.c_uint64),('used',C.c_uint64)]
class Proc(C.Structure):
    _fields_=[('pid',C.c_uint),('used',C.c_uint64),('i',C.c_uint),('j',C.c_uint)]
def sample():
    roots={}
    paths=(root/'logs/commands.tsv').read_text().splitlines()
    for line in paths:
        if 'cache/parallel-20261212' not in line:continue
        row=line.split('\t')
        if len(row)<2:continue
        name=row[1]
        f=root/'logs'/(name+'.pid')
        if f.exists() and not f.with_suffix('.exit').exists():
            v=f.read_text().strip()
            if v.isdigit():roots[int(v)]=name
    parents={}
    times={}
    for proc in psutil.process_iter(['pid','ppid','cpu_times']):
        i=proc.info
        tm=i['cpu_times']
        parents[i['pid']]=i['ppid']
        if tm:times[i['pid']]=tm.user+tm.system
    def own(pid):
        for _ in range(18):
            if pid in roots:return roots[pid]
            pid=parents.get(pid)
            if not pid:break
        return ''
    used=Mem();util=Util()
    lib.nvmlDeviceGetUtilizationRates(gpu,C.byref(util))
    lib.nvmlDeviceGetMemoryInfo(gpu,C.byref(used))
    others=0
    count=C.c_uint(256)
    entries=(Proc*256)()
    if lib.nvmlDeviceGetComputeRunningProcesses_v3(gpu,C.byref(count),entries)==0:
        others=sum(x.used for x in entries[:count.value] if not own(x.pid))//1048576
    else:others=-1
    return (time.time(),times,{pid:own(pid)for pid in times},util.gpu,used.used//1048576,others)
completion=root/'logs'/(sys.argv[1]+'.exit')
prev=sample()
stop=time.monotonic()+3*3600
with (staging/('load-'+sys.argv[1]+'.csv')).open('w',buffering=1)as f:
    w=csv.writer(f)
    w.writerow(['time','job','cpu_project','cpu_other','gpu_pct','gpu_MiB','gpu_other_compute_MiB'])
    while not completion.exists() and time.monotonic()<stop:
        time.sleep(1.0)
        ref,prev=prev,sample()
        t,d,owners,util,mem,other=prev
        delta=t-ref[0]
        per={}
        for pid,v in d.items():
            name=owners[pid]
            per[name]=per.get(name,0)+max(0,(v-ref[1].get(pid,v))/delta)
        outside=per.pop('',0)
        job=max(per,key=per.get,default='')
        w.writerow([round(t,3),job,round(sum(per.values()),3),round(outside,3),util,mem,other])
lib.nvmlShutdown()

