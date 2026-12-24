"""Build a portable, independently checked table of measured trials."""
from pathlib import Path
import math,statistics, json, csv, hashlib, sys, itertools
files=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
series={
# ID = folder containing completed measurements only.
# engine, physics device, camera output, API, method, color, short display name
'live-studio':('MuJoCo','CPU','Studio','Env','independent','#007664','MuJoCo · Studio'),
'live-isaac':('PhysX','CPU','Studio','Env','independent','#3962bd','PhysX CPU · Studio'),
'live-isgpu':('PhysX','GPU','Studio','Env','independent','#bc512c','PhysX GPU · Studio'),
'live-mj':('MuJoCo','CPU','MuJoCo','Env','independent','#007664','MuJoCo · штатный'),
'live-rtx':('PhysX','CPU','RTX Speed','Env','independent','#3962bd','PhysX CPU · RTX Speed'),
'live-rtxgpu':('PhysX','GPU','RTX Speed','Env','independent','#bc512c','PhysX GPU · RTX Speed'),
'wide-studio':('MuJoCo','CPU','Studio','Env','independent','#007664','MuJoCo · Studio'),
'wide-isaac':('PhysX','CPU','Studio','Env','independent','#3962bd','PhysX CPU · Studio'),
'wide-isgpu':('PhysX','GPU','Studio','Env','independent','#bc512c','PhysX GPU · Studio'),
'wide-mj':('MuJoCo','CPU','MuJoCo','Env','independent','#007664','MuJoCo · штатный'),
'wide-rtx':('PhysX','CPU','RTX Speed','Env','independent','#3962bd','PhysX CPU · RTX Speed'),
'wide-rtxgpu':('PhysX','GPU','RTX Speed','Env','independent','#bc512c','PhysX GPU · RTX Speed'),
'wide-gpstudio':('PhysX','GPU','Studio','tensor','proxy','#bc512c','PhysX GPU · пакет'),
'wide-nativestudio':('MuJoCo','CPU','Studio','C++','native','#007664','MuJoCo CPU · пакет'),
'hoststudio-cpu':('PhysX','CPU','Studio','tensor','host','#3962bd','PhysX CPU · цели'),
'hoststudio-gpu':('PhysX','GPU','Studio','tensor','host','#bc512c','PhysX GPU · цели'),
'gpstudio':('PhysX','GPU','Studio','tensor','proxy','#bc512c','PhysX GPU · пакет'),
'nativestudio':('MuJoCo','CPU','Studio','C++','native','#007664','MuJoCo CPU · пакет'),
'cpstudio':('PhysX','CPU','Studio','tensor','proxy','#3962bd','PhysX CPU · пакет'),
'mj':('MuJoCo','CPU','off','Env','independent','#007664','MuJoCo · Python'),
'kit-cpu':('PhysX','CPU','off','Env','independent','#3962bd','PhysX CPU · Python'),
'kit-gpu':('PhysX','GPU','off','Env','independent','#bc512c','PhysX GPU · Python'),
'hostcpu8':('PhysX','CPU','off','tensor','host','#8f639c','PhysX CPU · 8'),
'hostcpu16':('PhysX','CPU','off','tensor','host','#007664','PhysX CPU · 16'),
'hostcpu':('PhysX','CPU','off','tensor','host','#3962bd','PhysX CPU'),
'hostgpu':('PhysX','GPU','off','tensor','host','#bc512c','PhysX GPU'),
'cp':('PhysX','CPU','off','tensor','proxy','#3962bd','PhysX CPU · пакет'),
'gp':('PhysX','GPU','off','tensor','proxy','#bc512c','PhysX GPU · пакет'),
'native-f':('MuJoCo','CPU','off','C++','native','#9460a6','MuJoCo · серия 1'),
'native-q':('MuJoCo','CPU','off','C++','native','#3962bd','MuJoCo · серия 2'),
'native-clean':('MuJoCo','CPU','off','C++','native','#007664','MuJoCo CPU · C++'),
'moving':('PhysX','GPU','off','tensor','drop','#794a9b','GPU · падение пешек'),
'cpu-drop':('PhysX','CPU','off','tensor','drop','#3962bd','CPU · падение пешек'),
}
def obj(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rounded(d):return {k:round(v,8)if type(v)is float else v for k,v in d.items()}
def savecsv(name,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with (out/name).open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,cols)
        writer.writeheader()
        writer.writerows(map(rounded,rows))

def summary(d,meta,path):
    a=obj(path)
    n=int(path.stem)
    assert a['n']==n
    e,dev,quality,mode,kind,col,label=meta
    rows=a['rows']
    assert len(rows)>=3 and [r['trial']for r in rows]==list(range(len(rows))),path
    assert a.get('heldout',a.get('scene'))=='003656'
    assert a.get('episode_s',1)==1 and a.get('closed',True)
    is_rgb=quality!='off'
    env=mode=='Env'
    tensor=mode=='tensor'
    view=a.get('view')
    workers=a.get('workers',1)
    wide=d.startswith('wide-')
    side='1280x800' if wide else ('640x480' if is_rgb else '')
    sz=15129600 if wide else (10828800 if is_rgb else 0)
    base=dict(series=d,side_size=side,bytes_per_set=sz,engine=e,physics=dev,render=quality,method=kind,interface=mode,envs=n,
              workers=workers,render_workers=(view['workers'] if view else (workers if is_rgb else 0)))
    if tensor:
        assert a['device']==dev.lower() and not a['bare']
        assert a['route']==('host' if kind=='host' else 'proxy')
        assert a['force']==(kind!='host')
        assert a['thread_setting']==({'hostcpu8':8,'hostcpu16':16}.get(d,8 if dev=='GPU' and kind!='host' else 0))
        assert a['active']==(kind=='drop')
        assert not a['no_report'] and a['env_ids']==(dev=='GPU' and kind!='host')
        assert a['clear_before_reset'] and not a['update_usd']
        assert (a['tensor_device']=='cuda:0')==(dev=='GPU' and kind!='host')
        s=a['stats']; w=a['warmup']
        assert s['ok'] and ((s['gpu_mem_heap_solver']>0)==(dev=='GPU'))
        assert s['nb_dynamic_rigids']+s['nb_kinematic_rigids']==52*n and s['nb_static_rigids']==411*n
        assert s['nb_kinematic_rigids']==(20*n if kind=='host' else 0)
        assert s['nb_active_dynamic_rigids']>=32*n
        assert s['nb_box_shapes']+s['nb_convex_shapes']+s['nb_sphere_shapes']==619*n
        assert w['arm_pos_max_mm']<.2 and w['arm_rot_max_rad']<.01 and w['arm_vel_max']<.02 and w['arm_omega_max']<.02
        assert a['isolation']['count']==n and a['isolation']['drop_max_m']<.00005 and a['isolation']['other_max_m']<.004
        base.update(physx_threads=a['thread_setting'],tensor=a['tensor_device'],gpu_env_ids=a['env_ids'])
    else:
        assert a['engine']==('mujoco' if e=='MuJoCo'else 'isaac')
        assert a.get('gpu',False)==(dev=='GPU')
        assert a['synchronized']==(not env)
        if not env:assert a['force'] and a['synchronized']
        if d=='native-clean':
            assert a['quiet'] and max(a['background_cores'])<=.75
            assert all(x['outside_cores']>.75 for x in a['excluded'])
            assert all(x['outside_cores']<=.75 for x in rows)
            base.update(ignored_blocks=len(a['excluded']),max_external_cpu=max(a['background_cores']))
    if is_rgb and env:
        assert a['quality']==('mj' if d in ('live-mj','wide-mj') else quality.lower().replace(' ','-'))
        assert wide==a.get('wide',False)
        if wide:
            assert a['frame_bytes']==sz and a['sizes']==dict(shoulder_down=[1920,1080],wrist=[1280,720],left=[1280,800],right=[1280,800])
        assert len(a['init'])==n
        for cam in ['wrist','shoulder_down','left','right']:
            assert len({q['probe'][cam]for q in a['init']})==n
    if view:
        assert is_rgb and view['frame_bytes']==sz and min(view['unique_challenge'].values())==n
        assert view['images_with_warmup_and_challenge']==n*((len(rows)+1)*60+4)
        assert view['min_std']>8. and view['min_distinct']>=12 and view['worst_sparse_mae']<10.
    assert (view is not None)==(is_rgb and not env)
    fractions=[]
    for r in rows:
        t=r['sec']; x=r['throughput']
        assert r['n']==n and 0<t<7200 and abs(n/t-x)<1.e-5 and r.get('ticks',240)==240
        if not tensor:assert r['pose_err']<.000002 and r['vel_err']<.00002
        if tensor and kind!='drop':
            assert r['upright']>.95 and r['shift_max_mm']<10.
        if kind=='drop':
            assert r['first_drop_err_m']<.00012 and r['first_vz_err']<.005
        if is_rgb:
            assert r.get('images',r.get('rgb_images'))==60*n
            if env:assert r['min_distinct']>=12 and r['worst_sparse_mae']<10.
            fraction=(r['rgb_s']+r['acquire_s'])/statistics.mean(r['worker_wall']) if env else r['render_wall']/t
            assert 0. < fraction <= 1.
            fractions.append(fraction)
        trial=dict(**base,repeat=r['trial']+1,wall_s=t,sim_s_per_s=x,per_env_x=1/t,frames_s=x*60 if is_rgb else 0)
        trial.update({k:v for k,v in r.items()if k not in ('n','trial','sec','throughput','workers') and type(v) in (str,int,float)})
        if is_rgb:trial['rgb_pct']=100.*fraction
        attempts.append(trial)
    med=statistics.median
    rates=[r['throughput']for r in rows]
    rate=med(rates)
    lo=min(rates);hi=max(rates)
    q=dict(**base,repeats=len(rows),sps=rate,slow=lo,fast=hi,per_env=rate/n,seconds_per_sim_second=n/rate,
           step_ms=1000*n/(15*rate),images_s=60*rate if is_rgb else 0,images_measured=60*n*len(rows)if is_rgb else 0,
           frame_sets_s=15*rate if is_rgb else 0)
    if is_rgb:
        q.update(min_distinct=min(r['min_distinct']for r in rows)if env else view['min_distinct'],
                 sparse_mae_max=max(r['worst_sparse_mae']for r in rows)if env else view['worst_sparse_mae'])
        q.update(render_fraction=med(fractions),rgb_pct=100.*med(fractions),rgb_pct_low=100.*min(fractions),rgb_pct_high=100.*max(fractions))
    if a.get('memory'):
        q['board_mib']=max(m['board_mib']for m in a['memory'])
    if tensor:
        q.update(arm_err_max_mm=w['arm_pos_max_mm'],drop_err_max_um=a['isolation']['drop_max_m']*1.e6)
        if kind=='drop':
            q.update(repeated_max_mm=max(r['repeat_max_mm']for r in rows),max_deflection_mm=max(r['last_shift_mm']for r in rows),first_drop_err_um=max(r['first_drop_err_m']for r in rows)*1.e6)
        if kind!='drop':
            q.update(position_p99_max_mm=max(r['err_p99_mm'] for r in rows),position_max_mm=max(r['err_max_mm']for r in rows),
                       repeated_max_mm=max(r['repeat_max_mm']for r in rows))
    else:q.update(pose_err=max(r['pose_err']for r in rows),vel_err=max(r['vel_err']for r in rows))
    if 'force_nonzero_frac' in rows[0]:
        q['force_fraction_min']=min(r['force_nonzero_frac'] for r in rows)
        if kind!='drop':assert q['force_fraction_min']>.90,(d,n,q['force_fraction_min'])
    manifest[str(path.relative_to(files))]=sha(path)
    return rounded(q)
attempts=[];points=[];manifest={};data={}
for key,entry in series.items():
    measurements=[]
    for f in sorted((files/key).glob('[0-9]*.json'),key=lambda f:int(f.stem)):
        q=summary(key,entry,f)
        points.append(q)
        measurements.append(q)
    if measurements:data[key]=dict(name=entry[6],color=entry[5],values=measurements)
out_json=dict(series=data,points=len(points),runs=len(attempts),rgb_frames=sum(r['images_measured']for r in points),
            simulated_seconds=sum(x['envs'] for x in attempts))
(out/'data.json').write_text(json.dumps(out_json,ensure_ascii=False,indent=2,allow_nan=False))
savecsv('summary.csv',points);savecsv('runs.csv',attempts)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print({k:v for k,v in out_json.items()if k!='series'})
print('series',[(k,len(v['values']))for k,v in data.items()])

