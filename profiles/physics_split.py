"""Profile engine calls on a second pass of tests.benchmark, leaving installed sources intact.

Run from the root of the environment being measured, with its own PYTHONPATH and
Python (-P). argv[1] is the directory of the existing reference results, argv[2]
is a fresh measurements directory. The regular rates use the unmodified runs.
"""
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import numpy as np
from sorbonne import kit, mj
from sorbonne.paths import ROOT
from tests import benchmark as bench

# No logging in the measured worker loop. The synchronization point is the
# return of fetch_results, not the return of simulate.
HOOK = '''
    from time import perf_counter_ns as _now
    _timed_samples = []
    class _MeasureSimulation:
        def __init__(self, base):
            self._base = base
            self._begin = base.simulate
            self._end = base.fetch_results
        def __getattr__(self, key):
            return getattr(self._base, key)
        def simulate(self, dt, simtime):
            self._stamp = _now()
            return self._begin(dt, simtime)
        def fetch_results(self):
            result = self._end()
            _timed_samples.append(_now() - self._stamp)
            return result
    _old_physics_init = Physics.__init__
    def _profile_init(self, cfg):
        _old_physics_init(self, cfg)
        self.sim = _MeasureSimulation(self.sim)
    Physics.__init__ = _profile_init
'''
FINISH = '''
    import json
    with open(os.environ["SORBONNE_PROFILE_PHYSICS_OUTPUT"],"w") as _fp:
        json.dump(_timed_samples, _fp)
'''

class ProfileWorker:
    def __init__(self, path):
        origin = ROOT/'sorbonne/worker.py'
        text = origin.read_text()
        start = '    from sorbonne.physx import Physics\n'
        end = '    conn.close()\n'
        assert text.count(start)==text.count(end)==1
        self.launcher = path/'worker_measure.py'
        self.launcher.write_text(text.replace(start,start+HOOK).replace(end,end+FINISH))
        compile(self.launcher.read_bytes(), str(self.launcher), 'exec')
        self.original = origin
    def __getattr__(self,name):
        return getattr(subprocess,name)
    def Popen(self,args,**kwargs):
        assert Path(args[1])==self.original and str(args[3])=='0',args
        return subprocess.Popen([args[0],str(self.launcher),*args[2:]],**kwargs)

def read_table(path):
    with path.open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))

def load(path):
    return json.loads(path.read_text())

def profile(measurements,reference,engine,hz):
    mode = "off"
    case = measurements/str(hz)
    dst = case/engine/mode
    baseline = reference/engine/mode
    samples = []
    sample_file = case/(engine+'-ticks.json')
    old_step = mj.mj.mj_step
    now = time.perf_counter_ns
    def timed_step(model,data):
        t = now()
        result = old_step(model,data)
        samples.append(now()-t)
        return result
    try:
        if engine=="mujoco":
            mj.mj.mj_step = timed_step
        else:
            os.environ['SORBONNE_PROFILE_PHYSICS_OUTPUT'] = str(sample_file)
        bench.run(engine,mode,rate=hz,folder=case)
    finally:
        mj.mj.mj_step = old_step
        os.environ.pop('SORBONNE_PROFILE_PHYSICS_OUTPUT',None)
    if engine=="isaac":
        samples = load(sample_file)
    else:
        sample_file.write_text(json.dumps(samples))
    saved = load(dst/'metrics.json')
    base = load(baseline/'metrics.json')
    for k in ('cfg','steps','holdout','warmup','repeats','names','thread_limits'):
        assert saved[k]==base[k],(k,saved[k],base[k])
    assert not saved['done']['children']
    a = np.load(dst/'trajectory.npy',allow_pickle=False)
    b = np.load(baseline/'trajectory.npy',allow_pickle=False)
    assert a.shape==b.shape==(6,15,34,22)
    delta = bench.equal(a,b)
    assert delta['pose_max']<2e-6 and delta['velocity_max']<2e-5,delta
    ordinary = read_table(baseline/'times.csv')
    observed = read_table(dst/'times.csv')
    assert len(ordinary)==len(observed)==90
    assert all(x[k]==y[k] for x,y in zip(ordinary,observed) for k in ('kind','iteration','tick','contacts'))
    # bench.run does one initial moving warmup, then six resets,
    # four warm-up steps and 15 measured observations per trial, followed
    # by one extra step after configure_render("off") to check shutdown.
    assert saved['warmup']==4 and saved['repeats']==3 and saved['steps']==15
    ticks_per_obs = hz//15
    assert len(samples)==(1+6*(4+15)+1)*ticks_per_obs,(len(samples),hz)
    ticks = np.asarray(samples,dtype=np.int64)[ticks_per_obs:-ticks_per_obs].reshape(6,19,ticks_per_obs)[:,4:,:]
    rows = []
    for i, (standard,trial) in enumerate(zip(base['trial'],saved['trial'])):
        kind,repeat = standard['kind'],standard['iteration']
        assert (kind,repeat)==(trial['kind'],trial['iteration'])
        def times(table,key):
            rr=[float(x[key]) for x in table if x['kind']==kind and int(x['iteration'])==repeat]
            assert len(rr)==15
            return sum(rr)
        engine_ms = ticks[i].sum()/1.e6
        assert ticks[i].size==hz and (ticks[i]>0).all()
        assert 0<engine_ms<=times(observed,'physics')<=trial['loop_ms']
        assert times(ordinary,'physics')<=standard['loop_ms']
        rows.append(dict(engine=engine,physics_hz=hz,sequence="003656",kind=kind,repeat=repeat+1,steps=15,
                         ticks=hz,engine_ms=round(float(engine_ms),6),
                         instrumented_physics_ms=round(times(observed,'physics'),6),
                         instrumented_step_ms=round(trial['loop_ms'],6),
                         physics_ms=round(times(ordinary,'physics'),6),
                         step_ms=round(standard['loop_ms'],6),
                         realtime_factor=round(1000/standard['loop_ms'],6),**delta))
    for kind in ('static','motion'):
        print('RESULT',engine,hz,kind,*[round(statistics.median(r[k]for r in rows if r['kind']==kind),3)
            for k in ('engine_ms','instrumented_physics_ms','instrumented_step_ms','physics_ms','step_ms','realtime_factor')],delta)
    return rows

if __name__=="__main__":
    ref = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    out.mkdir(exist_ok=True,parents=True)
    # Build matching uninstrumented 960 Hz controls in a separate folder.
    # The 240 Hz controls come from the actual fresh installation benchmark.
    for engine in ("mujoco","isaac"):
        bench.run(engine,"off",rate=960,folder=out/"bench-960")
    kit.subprocess = ProfileWorker(out)
    data = []
    for rate in (240,960):
        for engine in ('mujoco','isaac'):
            baseline = ref/'bench' if rate==240 else out/'bench-960'
            data.extend(profile(out,baseline,engine,rate))
    assert len(data)==24
    with (out/"physics-second.csv").open("w",encoding='utf-8-sig',newline="") as file:
        writer=csv.DictWriter(file,list(data[0]))
        writer.writeheader()
        writer.writerows(data)

