"""Independent arithmetic, completeness and sphere/pad transfer checks on saved data."""
import argparse, csv, hashlib, json, statistics, math
from pathlib import Path
from run import CASES, PUSH

def load(path):
    return json.loads(path.read_bytes())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def worst(xs):return max(map(abs,xs),default=0.)
def verify_contacts(raw,complete):
    baseline=raw/'pushCPU2'/'push-4.json'
    if not baseline.exists():
        if complete:raise FileNotFoundError(baseline)
        return {}
    ref=load(baseline)['results']
    assert len(ref)==9
    cases={}
    for name,(spec,n)in PUSH.items():
        path=raw/name/f'push-{n}.json'
        if not path.exists():
            if complete:raise FileNotFoundError(path)
            continue
        test=load(path)
        assert test['n']==n and len(test['results'])==len(ref)
        assert test['backend']==spec.split()[0]
        assert test['route']==spec.split()[2] and test['env_ids']==('--env-ids'in spec)
        assert test['stats']['ok'] and ((test['stats']['gpu_mem_heap_solver']>0)==(test['backend']=='gpu'))
        assert test['lag']==0
        negative=name in ('pushGPU0','pushGPU1')
        peaks=[];rows=[]
        for i,(v,base)in enumerate(zip(test['results'],ref)):
            assert v['test']==base['test']
            for field in ('observed','velocity'):
                assert len(v[field])==n and all(len(seq)==15 and all(map(math.isfinite,seq)) for seq in v[field])
            still=worst(x for lane in v['observed'][1::2] for x in lane)
            assert still<.002
            if i==0:assert worst(x for row in v['observed'] for x in row)<.002
            # The first CPU environment has its origin at the calibration origin.
            # Compare the complete moving time series to that lane at every tick.
            def compare(key):
                return worst(x-y for row in v[key][::2]for x,y in zip(row,base[key][0]))
            position=compare('observed')
            speed=compare('velocity')
            if not negative:
                assert position<.01 and speed<.001,(name,i,position,speed)
            rec=dict(command=v['test'],moving_last_mm=statistics.mean(lane[-1] for lane in v['observed'][::2]),
                stationary_max_mm=still,peak_axial_m_s=max(max(lane) for lane in v['velocity'][::2]),
                cpu_reference_diff_max_mm=position,cpu_reference_diff_max_m_s=speed)
            if i in (1,2):
                rms=math.sqrt(statistics.mean((a-b)**2 for lane in v['observed'][::2] for a,b in zip(lane,base['single'])))
                assert abs(rms-v['vs_single_rmse'])<1.e-7
                rec['solo_profile_rmse_mm']=rms
                if not negative:assert rms<.01 and rec['peak_axial_m_s']>.20
                peaks.append(rec['peak_axial_m_s'])
            rows.append(rec)
        if negative:assert max(peaks)<.01
        cases[name]=dict(n=n,device=test['backend'],route=test['route'],negative_control=negative,
            shared_coordinates=test['env_ids'],sha256=sha(path),trials=rows)
    return cases

def validate_load(raw,sel):
    folder=raw/'load'
    if not folder.is_dir():return {}
    # Recalculate overlapping sample windows from the supplied aggregate
    # traces using only the standard library, independently of the launcher.
    def verify(path,observations,want):
        cores=[];memory=[]
        for row in load(path)['rows']:
            a,b=row['begin_unix'],row['end_unix']
            chunk=[v for v in observations if v[1]>=a and v[0]<=b]
            assert chunk and chunk[-1][1]>=b-.02 and chunk[0][0]<=a+.02
            cores.append(statistics.mean(v[2]for v in chunk))
            memory.append(max(v[3]for v in chunk))
        assert abs(max(cores)-want['other_cores_max_block'])<1e-8
        assert max(memory)==want['other_compute_mib_max']
        assert want['qualified']==(max(cores)<=sel['policy']['max_other_cores']and max(memory)<=sel['policy']['max_other_compute_mib']and min(memory)>=0)
    before={}
    for name in ['load-nativeFquiet.csv','load-D455PackedMJ.csv']:
        f=folder/name
        if not f.exists():continue
        then=None
        with f.open()as fp:
            for sample in csv.DictReader(fp):
                now=float(sample['time'])
                if then is not None and 0<now-then<2.5:
                    before[now]=(then,now,float(sample['cpu_other']),float(sample['gpu_other_compute_MiB']))
                then=now
    stream=[before[t]for t in sorted(before)]
    if stream:
        for key,want in sel['first'].items():
            f=raw/'first'/key
            if not f.is_file():f=raw/key
            verify(f,stream,want)
    completed=set()
    for attempt in sel['attempts']:
        if not attempt['selected']:
            assert not (attempt['load'] and attempt['load']['qualified'])
            continue
        key=attempt['key']
        assert key not in completed
        completed.add(key)
        name=Path(attempt['file']).parts[0]
        with (folder/(name+'.csv')).open()as fp:
            trace=[tuple(map(float,row))for row in csv.reader(fp)]
        verify(raw/key,trace,attempt['load'])
    return dict(checked_originals=len(sel['first'])if stream else 0,checked_repeats=len(completed),
        sha256={f.name:sha(f)for f in sorted(folder.glob('*.csv'))})

def readback(raw,out,evidence,controlled=False):
    points=[]
    prefix='receiver-clean'if controlled else 'receiver'
    key='readback_clean'if controlled else 'readback'
    for width,height in [(640,480),(1280,800)]:
        file=raw/f'{prefix}-{width}/record.json'
        if not file.is_file():continue
        d=load(file)
        assert d['side_size']==[width,height] and d['engine']=='isaac'and d['physics']=='cpu'
        assert d['metadata']['device']=='cuda:0'
        assert [(v['kind'],v['pair'],v['endpoint'])for v in d['blocks']]==[
            (scene,i,k) for scene in ['static','motion']for i in range(6)
            for k in (['host','kit_cuda'] if i%2==0 else ['kit_cuda','host'])]
        if controlled:
            cores=[];memory=[];last=0.
            for block in d['blocks']:
                a,b=block['begin_unix'],block['end_unix']
                assert a>=last and b>a and abs((b-a)*1000-block['wall_ms'])<5
                last=b
                chunk=[v for v in d['load_trace']if v[0]<=b and v[1]>=a]
                assert chunk and chunk[0][0]<=a+.02 and chunk[-1][1]>=b-.02
                assert all(0<=v[2]and 0<=v[3]<=2304 and v[0]<v[1] for v in chunk)
                assert all(abs(t[1]-u[0])<1e-6 for t,u in zip(chunk,chunk[1:]))
                cores.append(statistics.mean(v[2]for v in chunk));memory.append(max(v[3]for v in chunk))
            assert 0<d['attempt']and d['external_load']['qualified']and max(cores)<=.75
            assert abs(max(cores)-d['external_load']['other_cores_max_block'])<1e-7
            assert max(memory)==d['external_load']['other_compute_mib_max']
        assert (len(d['checks']),len(d['blocks']),len(d['steps']),len(d['metrics']))==(96,24,360,4)
        for t in d['blocks']:
            assert t['pose_max']<2e-6 and t['velocity_max']<2e-5
        for t in d['checks']:
            w,h={'shoulder_down':(1920,1080),'wrist':(1280,720),'left':(width,height),'right':(width,height)}[t['camera']]
            assert 0<=t['mean']<.03 and t['count']==w*h*3
        for kind in ['static','motion']:
            pairs={}
            steps={}
            values={}
            for endpoint in ['host','kit_cuda']:
                def select(rows):
                    return [r for r in d[rows] if (r['kind'],r['endpoint'])==(kind,endpoint)]
                blocks=select('blocks')
                shots=select('steps')
                ref=select('checks')
                assert len(blocks)==6 and [r['pair']for r in blocks]==list(range(6))
                assert len(shots)==90 and len(ref)==24
                assert len({(r['pair'],r['camera'])for r in ref})==24
                for b in blocks:
                    these=[r for r in shots if r['pair']==b['pair']]
                    assert [r['frame']for r in these]==list(range(1,16))
                    assert all(r['ready']>0 and r['physics']>0 and r['step']>=r['ready'] for r in these)
                    assert 0<=b['wall_ms']-sum(r['step']for r in these)<50
                pairs[endpoint]=[b['wall_ms']for b in blocks]
                values[endpoint]=statistics.median(pairs[endpoint])
                m,=select('metrics')
                assert m['mode']=='rtx-speed'and m['blocks']==6 and m['n']==90
                assert abs(m['median15']-values[endpoint])<1e-6
                assert m['steps_ok']==sum(x['step']<=1000/15 for x in shots)
                for field in ('step','ready','physics','render','rgb','annotator','device_to_host','mailbox'):
                    data=[t[field]for t in shots]
                    assert abs(statistics.median(data)-m[field+'_p50'])<1e-6
                    assert abs(statistics.quantiles(data,n=100,method='inclusive')[94]-m[field+'_p95'])<1e-6
                steps[endpoint]=m
            dt=[(a-b)/15 for a,b in zip(pairs['host'],pairs['kit_cuda'])]
            assert abs(statistics.median(dt)-d['benefit'][kind]['median_ms'])<1.e-6
            points.append(dict(profile=f'{width}x{height}',kind=kind,cpu15_ms=values['host'],cuda15_ms=values['kit_cuda'],
               relative_saved_pct=100*(1-values['kit_cuda']/values['host']),paired_profit_ms=statistics.median(dt),
               cuda_wins=sum(t>0 for t in dt),pairs=6,host_ok=steps['host']['steps_ok'],cuda_ok=steps['kit_cuda']['steps_ok'],
               host_p95_ms=steps['host']['step_p95'],cuda_p95_ms=steps['kit_cuda']['step_p95'],sha256=sha(file)))
    if points:
        evidence[key]=points
        with (out/(prefix+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(points[0]))
            writer.writeheader()
            writer.writerows(points)

def lighting(raw,out,evidence):
    source=raw/'light'
    if not (source/'record.json').is_file():return
    f=Path(__file__).with_name('light_plan.json')
    assert sha(f)=='25ed45b50fd362b7b812bce11a8e1f864d3d422164118ab424c37ca3fddb61fc'
    verdict=load(f)
    d=load(source/'record.json')
    assert len(d['movies'])==40 and len(d['photos'])==verdict['photos']==49
    assert sha(source/'map.csv')==d['map_sha256']
    with (source/'map.csv').open()as fp:timeline=list(csv.DictReader(fp))
    assert len(timeline)==d['overview_frames']
    assert all(int(r['view_frame'])==i and abs(i/2-float(r['view_s']))<1e-8 for i,r in enumerate(timeline))
    actual=[]
    for group in verdict['video']:
        assert len(group['source_pts'])==group['returned']
        for pts in group['source_pts']:
            # Native decoder returns a mixture of source PTS and query
            # timestamps. Select the displayed (preceding) half-second tile.
            # The burned frame number/timestamp was checked manually as well.
            i=math.floor((pts+1.e-4)*d['overview_fps'])
            assert 0<=i<len(timeline)and -.0001<pts-i/2<.5
            actual.append(timeline[i])
    assert len(actual)==54
    assert len(d['controls'])==4 and all((v['line'][0]>240 if v['led']=='on'else v['line'][0]<200)for v in d['controls'])
    table=[]
    seen=set()
    nframes=0
    side_rates=[]
    for film in d['movies']:
        session=film['session'][9:15]
        seen.add(session)
        assert not film['audio'] and film['frames']>0 and film['first_s']==0.
        assert film['low_contrast_frames']==0
        assert film['frames']==film['samples']+film['duplicates']
        csv_file=source/film['signal_csv']
        assert sha(csv_file)==film['signal_sha256']
        with csv_file.open()as fp:trace=list(csv.DictReader(fp))
        nframes+=len(trace)
        assert len(trace)==film['frames']
        assert all(float(v['frame'])==i and abs(float(v['pts'])-i/15)<.006 for i,v in enumerate(trace))
        key=film['stream']
        pts=[float(v[key])for v in actual if v['session']==session and v[key]]
        assert len(pts)>=2
        signal=''
        if key in ['left','right']:
            side_rates.append(film['sample_rate'])
            assert film['native_rate']==[1280,800,15]
            signal=max(float(row['line'])for row in trace)
            assert abs(signal-film['quantiles'][-1][0])<1e-5
            if key=='left':assert signal<190
        notes=verdict['reason']
        if session in ['194915','204054']:notes+=' '+verdict['exception']
        direct=key in ('left','right','wrist')
        if not direct:notes='По синхронным боковым камерам и запястью. '+notes
        table.append(dict(medium='video',path=film['path'],sha256=film['sha256'],camera=film['camera'],stream=key,session=session,
          source='real',LED=verdict['decision'],confidence='medium'if session in ['194915','204054']or not direct else 'high',
          frames=film['frames'],from_s=0,until_s=round(film['end_s'],6),audio='no track',source_hz=round(film['sample_rate'],4),
          line_signal_max=signal,native_pts_s=' '.join(f'{v:.3f}'for v in sorted(set(pts))),photo_id='',evidence=notes))
    assert len(seen)==8 and nframes==23082
    for pic in d['photos']:
        name=Path(pic['path'])
        k=pic['camera']
        notes='По снимку и группе ближайших по времени ракурсов. Тёмные стойки, отсутствуют ломаные отражения полос на рабочей поверхности.'
        if k=='unknown':
            k={41:'wrist',46:'wrist',47:'shoulder_down',48:'right',49:'left'}[pic['id']]
            notes='Камера определена по изображению и индексу в имени. Нет сопроводительного JSON этого снимка. '+notes
        if pic['id']==41:notes='Крупный план части доски, ленты за кадром. Выключенное состояние предполагается по непрерывной записи 212523.'
        table.append(dict(medium='photo',path=pic['path'],sha256=pic['sha256'],camera=k,stream='',session=name.parent.name[14:20],
          source='real',LED='off',confidence='medium'if k not in ('left','right')or pic['id']>=41 or pic['id']in [19,20]else 'high',
          frames=1,from_s='',until_s='',audio='',source_hz='',line_signal_max=pic.get('line',[''])[0],native_pts_s='',photo_id=pic['id'],evidence=notes))
    assert len(table)==len({r['path']for r in table})==89
    with (out/'light.csv').open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0].keys()))
        writer.writeheader();writer.writerows(table)
    evidence['light']=dict(videos=40,photos=49,frames=nframes,native_samples=len(actual),streams=5,sessions=len(seen),
        decision=verdict['decision'],source_cutoff=verdict['cutoff'],profile_min_hz=min(side_rates),profile_max_hz=max(side_rates),
        sha256=sha(source/'record.json'),plan_sha256=sha(Path(__file__).with_name('light_plan.json')),ledger_sha256=sha(out/'light.csv'))

def detail_checks(raw,out,evidence):
    source=Path(__file__).with_name('detail_plan.json')
    assert sha(source)=='e6c07507bb75297921eb8aeeb9efd92dbe31d29556086457a45f238e88f480fa'
    plan=load(source)
    letter=source.with_name(plan['source'])
    expected=load(letter)
    report={};rows=[]
    for quality in plan['qualities']:
        f=raw/('detail-'+quality)/'record.json'
        if not f.is_file():continue
        d=load(f)
        assert not d['led'] and d['mode']==quality
        assert d['plan_sha256']==sha(source) and d['source_sha256']==sha(letter)
        assert len(d['rows'])==16
        totals={}
        for tag in ['small','wide']:
            subset=[r for r in d['rows']if r['profile']==tag]
            for split in ['validation','development']:
                sub=[r for r in subset if r['split']==split]
                assert {(v['session'],v['camera'])for v in sub}=={(s,c)for s in expected[split]for c in expected['expected_sides']}
            for r in subset:
                assert r['mask_pixels']>5000 and 0<=r['f1_1']<=r['f1_3']<=1 and 0<=r['shifted']<=1
                assert len(r['sha256'])==64 and 0<=r['centre']<=255 and 0<=r['board']<=255
                rows.append(dict(mode=quality,**r))
            use=[r for r in subset if r['split']=='validation']
            assert len(use)==6
            totals[tag]={field:statistics.mean(r[field]for r in use)for field in ('centre','board','f1_1','f1_3','shifted')}
            for key,v in totals[tag].items():assert abs(v-d['means'][tag][key])<1e-10
        full=raw/('real-full'if quality=='studio'else 'real-'+quality)/'record.json'
        again=None
        if full.is_file():
            ref=load(full)
            assert [ref['sessions'][s]['pose_sha256']for s in expected['development']+expected['validation']]==d['inputs']
            other=next(a for a in ref['means']if a['group']=='validation'and a['led']==False)
            again={k:abs(other[k]-totals['wide'][j])for k,j in [('centre','centre'),('board','board'),('f1','f1_3')]}
        report[quality]=dict(sha256=sha(f),metrics=totals,repeat_differences=again)
    if report:
        evidence['detail']=report
        with (out/'detail.csv').open('w',encoding='utf-8-sig',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)

def cadence(raw,out,evidence):
    from cadence import COUNTS
    all_steps=[]
    overview=[]
    for name,counts in COUNTS.items():
        spec=CASES[name][2].split()
        engine=spec[spec.index('--engine')+1]
        quality=spec[spec.index('--quality')+1]
        full='--wide'in spec
        side=[1280,800] if full else [640,480]
        board='GPU'if '--gpu'in spec else 'CPU'
        for n in counts:
            f=raw/('cadence-'+name)/f'{n}.json'
            if not f.exists():continue
            d=load(f)
            assert d['synchronized'] and d['engine']==engine and d['quality']==quality
            assert d['n']==n and d['gpu']==(board=='GPU') and d['wide']==full
            assert d['frame_bytes']==(15129600 if full else 10828800)
            assert d['sizes']==dict(shoulder_down=[1920,1080],wrist=[1280,720],left=side,right=side)
            assert len(d['rows'])==5 and len(d['init'])==n and d['closed']
            for camera in d['sizes']:
                assert len({v['probe'][camera]for v in d['init']})==n
            data=[]
            fast=0
            cores=[]
            memory=[]
            for i,r in enumerate(d['rows']):
                assert r['trial']==i and r['images']==60*n
                assert r['min_contacts']>0 and r['min_distinct']>=12 and r['worst_sparse_mae']<10.
                assert r['pose_err']<2.e-6 and r['vel_err']<2.e-5
                stamps=r['ready_ns']
                assert len(stamps)==n and all(len(a)==15 for a in stamps)
                last=0
                for j,group in enumerate(zip(*stamps)):
                    assert min(group)>last
                    wall_ns=max(group)-last
                    assert wall_ns==r['step_ns'][j]
                    last=max(group)
                    data.append(wall_ns/1.e6)
                    all_steps.append(dict(series=name,envs=n,repeat=i+1,step=j+1,ms=wall_ns/1.e6,
                        hit=wall_ns*15<=1000000000,skew_ms=(max(group)-min(group))/1.e6))
                assert abs(r['sec']-last*1e-9)<1e-8 and abs(r['throughput']-n/r['sec'])<1e-8
                if r['sec']<=1:fast+=1
                load_samples=[v for v in d['load_trace']if v[0]<=r['end_unix'] and v[1]>=r['begin_unix']]
                assert load_samples and load_samples[0][0]<=r['begin_unix']+.02 and load_samples[-1][1]>=r['end_unix']-.02
                cores.append(statistics.mean(v[2]for v in load_samples))
                memory.append(max(v[3]for v in load_samples))
            assert abs(max(cores)-d['external_load']['other_cores_max_block'])<1e-7
            assert max(cores)<=.75 and min(memory)>=0 and max(memory)<=2304
            assert len(data)==75
            overview.append(dict(series=name,engine=engine,physics=board,renderer=quality,profile=f'{side[0]}x{side[1]}',
             envs=n,repeats=5,steps=len(data),sps=statistics.median(v['throughput']for v in d['rows']),seconds_ok=fast,
             step_p50_ms=statistics.median(data),step_p95_ms=statistics.quantiles(data,n=100,method='inclusive')[94],
             step_max_ms=max(data),steps_ok=sum(v<=1000/15 for v in data),sha256=sha(f)))
    if overview:
        evidence['cadence']=overview
        for key,rows in [('cadence',overview),('cadence-steps',all_steps)]:
            with (out/(key+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
                writer=csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader();writer.writerows(rows)

def reference_checks(raw,evidence):
    ref={}
    signature={}
    plan=Path(__file__).with_name('view_plan.json')
    for key,mode,engine in [('real-full','studio','mujoco'),('real-cycles','cycles','mujoco'),('real-mj','mj','mujoco'),('real-rtx-speed','rtx-speed','isaac')]:
        root=raw/key
        path=root/'record.json'
        if not path.is_file():continue
        d=load(path)
        assert sha(plan)==d['plan_sha256']=='817dafe96ed6fcd2d583412212fa15cb528c9d9ee4d70e2dec17ec4d03cd69d0'
        assert d['plan']==load(plan) and (d['quality'],d['engine'])==(mode,engine)
        assert len(d['rows'])==16 and len(d['means'])==4 and len(d['sessions'])==4
        if not signature:signature=d['sessions']
        assert d['sessions']==signature
        for session,v in signature.items():
            assert v['pieces']==32 and len(v['q'])==6 and len(v['views'])==2 and abs(v['clock_difference_s'])<1.
            for k,cam in v['views'].items():
                assert cam['serial']=={'left':'333422301701','right':'341522301364'}[k]
                assert cam['K_max_px']<.01 and cam['rotated_jpeg_to_video']<cam['raw_jpeg_to_video']
        assert {a['camera']for a in d['files']}=={'left','right'}
        for a in d['files']:
            assert a['session']==d['plan']['development'][0]
            assert a['real_sha256']==signature[a['session']]['views'][a['camera']]['sha256']
            for kind,ext in [('real','jpg'),('sim','png'),('sim-off','png')]:
                asset=root/(a['camera']+'-'+kind+'.'+ext)
                if asset.is_file():assert sha(asset)==a[kind.replace('-','_')+'_sha256']
        keys={(a['group'],a['led'])for a in d['means']}
        assert keys=={(group,led)for group in ('development','validation')for led in [True,False]}
        for m in d['means']:
            group=m['group']
            samples=[r for r in d['rows']if r['group']==group and r['led']==m['led']]
            assert len(samples)==m['n']==(6 if group=='validation'else 2)
            assert {(r['session'],r['camera'])for r in samples}=={(sess,k)for sess in d['plan'][group]for k in d['plan']['expected_sides']}
            for r in samples:
                assert r['board_px']>5000 and r['real_edges']>0 and r['sim_edges']>0
                assert all(0<=r[k]<=255 for k in ['full','centre','wings','board'])
                assert abs(r['full']-(r['centre']*(1280-214)+214*r['wings'])/1280)<1.e-10
                assert 0<=r['f1']<=1 and abs(r['f1']*(r['recall']+r['precision'])-2*r['recall']*r['precision'])<1.e-10
            for field in ('full','centre','wings','board','precision','recall','f1'):
                assert abs(m[field]-statistics.mean(r[field]for r in samples))<1.e-10
        ref[key]=dict(sha256=sha(path),quality=mode,engine=engine,validation=[m for m in d['means'] if m['group']=='validation'])
    if ref:evidence['reference']=ref
    cycles={}
    for engine in ('mujoco','isaac'):
        root=raw/('cycles-'+engine)
        path=root/'record.json'
        if not path.is_file():continue
        d=load(path)
        assert (d['engine'],d['quality'])==(engine,'cycles') and len(d['trials'])==3
        assert d['profile']['rgb_set_bytes']==15129600
        assert len(d['checks'])==12
        shift=worst(x for r in d['checks'] if r['camera']in ('left','right') for x in r['shift_xy_px'])
        assert shift<3.
        assert all(r['mae']<10 and r['correlation']>.9 for r in d['checks'])
        trials=d['trials']
        for t in trials:
            assert len(t['step_ns'])==15 and t['wall_s']>0 and abs(sum(t['step_ns'])*1e-9-t['wall_s'])<1e-8
            assert t['error_max']<2e-5 and t['min_contacts']>0 and min(t['distinct'].values())>=12
            assert len(t['distinct'])==4
        runs=[t['wall_s']for t in trials]
        ns=[dt*1.e-9 for t in trials for dt in t['step_ns']]
        cycles[engine]=dict(sha256=sha(path),runs_s=runs,median_s=statistics.median(runs),p50_s=statistics.median(ns),p95_s=statistics.quantiles(ns,n=100,method='inclusive')[94],shift=shift)
    if cycles:evidence['cycles']=cycles

def sensor_checks(raw,out,evidence):
    source=Path(__file__).with_name('view_plan.json')
    plan=load(source)
    rows=[];result={}
    for q in ['studio','mj','rtx-speed','cycles']:
        root=raw/('lens-'+q)
        if not (root/'record.json').is_file():continue
        real=raw/('real-full'if q=='studio'else 'real-'+q)/'record.json'
        reference=load(real)['sessions'] if real.exists()else {}
        f=root/'record.json'
        v=load(f)
        assert v['mode']==q and v['engine']==('isaac' if q=='rtx-speed'else 'mujoco')
        assert v['led']is False and v['plan_sha256']==sha(source)
        assert len(v['rows'])==8 and set(v['images'])==set(plan['expected_sides'])
        native_bounds={}
        for cam,assets in v['images'].items():
            assert set(assets)=={'native','sensor'}
            for tag,item in assets.items():
                assert item['name']==cam+'-'+tag+'.webp'
                asset=root/item['name']
                assert sha(asset)==item['sha256']
                b=asset.read_bytes()
                assert b[:4]==b'RIFF' and b[8:16]==b'WEBPVP8L' and b[20]==47
                dim=int.from_bytes(b[21:25],'little')
                assert ((dim & 0x3fff)+1,((dim>>14)&0x3fff)+1)==(1280,800)
            assert assets['native']['rgb_sha256']!=assets['sensor']['rgb_sha256']
        for sub in ['development','validation']:
            data=[r for r in v['rows']if r['group']==sub]
            assert {(r['session'],r['camera'])for r in data}=={(s,c)for s in plan[sub]for c in plan['expected_sides']}
            for r in data:
                assert r['tick']==r['after_tick']==0 and r['shape']==[800,1280,3]
                assert 0<=r['response_mae']<.03 and 0<r['difference']<255
                if reference:
                    state=reference[r['session']]
                    assert state['pose_sha256']==r['pose'] and state['views'][r['camera']]['sha256']==r['real']
                assert set(r['scores'])=={'native','distorted','sensor'}
                for tag,a in r['scores'].items():
                    assert all(0<=a[m]<=255 for m in ['full','centre','wings','board'])
                    p,t=a['precision'],a['recall']
                    assert 0<p<=1 and 0<t<=1 and abs(a['f1']-2*p*t/(p+t))<1e-10
                    rows.append(dict(mode=q,group=sub,session=r['session'],camera=r['camera'],stage=tag,**a))
        for tag in ['native','distorted','sensor']:
            values={k:statistics.mean(r['scores'][tag][k]for r in data)for k in ('full','centre','wings','board','f1')}
            for key,x in values.items():assert abs(x-v['means'][tag][key])<1e-10
            native_bounds[tag]=values
        result[q]=dict(means=native_bounds,worst_repeat_mae=max(x['response_mae']for x in v['rows']),sha256=sha(f))
    if result:
        with (out/'lens.csv').open('w',encoding='utf-8-sig',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        evidence['lens']=result

def timeline_checks(raw,out,evidence):
    from steady import SELECT,PREPARED,STEPS,REPEATS
    summaries=[];lines=[];probes=[];intervals=[]
    grid={**SELECT,**PREPARED}
    tests=list(grid.items())+[(f'recheck{i}-'+k,ns)for i in range(1,4)for k,ns in grid.items()]
    for series,ns in tests:
        key=series.split('-',1)[1] if series.startswith('recheck') else series
        spec=CASES[key.replace('prime-','wide-')][2].split()
        for n in ns:
            f=raw/('steady-'+series)/(str(n)+'.json')
            if not f.exists():continue
            data=load(f)
            assert data['n']==n and data['series']==key and data['scene']=='003656'
            if series.startswith('recheck'):
                i=int(series.split('-')[0].removeprefix('recheck'))
                previous=key if i==1 else f'recheck{i-1}-'+key
                assert data['recheck']==i and data['prior_file']=='steady-'+previous
                base,=[v for v in summaries if v['series']==previous and v['envs']==n]
                assert base['low_load']<REPEATS
            assert data['engine']==spec[spec.index('--engine')+1] and data['quality']==spec[spec.index('--quality')+1]
            assert data['gpu']==('--gpu'in spec)and data['closed']
            assert data['frame_bytes']==15129600 and data['cycle_steps']==30
            assert len(data['init'])==n and len(data['rows'])==REPEATS
            for k in ('left','right','wrist','shoulder_down'):
                assert len({r[k]for r in data['init']})==n
            blocks=[];all_ms=[];hardware=[];per_second=[]
            for i,r in enumerate([data['warmup'],*data['rows']],-1):
                m=15 if i==-1 else STEPS
                assert len(r['lanes'])==n and r['trial']==i
                first=min(v['t0']for v in r['lanes'])
                origin=first
                assert len(r['step_ns'])==m
                for lane in r['lanes']:
                    assert len(lane['ready'])==m and lane['min_contacts']>0
                    assert 0<=lane['pose_err']<2e-6 and 0<=lane['vel_err']<2e-5
                    assert len(lane['distinct'])==4 and min(lane['distinct'].values())>=12
                    assert lane['ticks']==[16*(j+4)for j in range(15,m+1,15)]
                    assert lane['rss_start_mib']>0 and lane['rss_end_mib']>0
                for j,end in enumerate(zip(*(a['ready'] for a in r['lanes']))):
                    assert min(end)>origin and max(end)-origin==r['step_ns'][j]
                    origin=max(end)
                assert abs((origin-first)*1e-9-r['wall_s'])<1e-7
                assert abs(n*m/(15*r['wall_s'])-r['throughput'])<1e-7
                if i==-1:continue
                trace=r['load_trace']
                a=min(t['begin_unix']for t in r['lanes'])
                b=max(t['end_unix']for t in r['lanes'])
                assert a==r['begin_unix']and b==r['end_unix']and abs(b-a-r['wall_s'])<.1
                assert trace and trace[0][0]<=a+.02 and trace[-1][1]>=b-.02
                assert all(u[0]<=b and u[1]>=a and u[3]>=0 and u[2]>=0 for u in trace)
                assert all(abs(v[1]-u[0])<1e-6 for v,u in zip(trace,trace[1:]))
                cpu=statistics.mean(x[2]for x in trace);mem=max(x[3]for x in trace)
                assert abs(cpu-r['load']['other_cores_max_block'])<1e-7 and mem==r['load']['other_compute_mib_max']
                assert r['load']['qualified']==(cpu<=.75 and mem<=2304)
                ms=[x/1e6 for x in r['step_ns']]
                all_ms.extend(ms)
                elapsed_ns=0;overlap=0;busy=0
                for j,dt in enumerate(r['step_ns'],1):
                    left=a+elapsed_ns*1e-9
                    elapsed_ns+=dt
                    right=a+elapsed_ns*1e-9
                    slots=[q for q in trace if q[0]<=right and q[1]>=left]
                    assert slots and slots[0][0]<=left+.02 and slots[-1][1]>=right-.02
                    peak=max(q[2]for q in slots);other=max(q[3]for q in slots)
                    high=peak>.75 or other>2304
                    busy+=high;overlap+=high and dt*15>1000000000
                    intervals.append(dict(series=series,envs=n,repeat=i+1,step=j,sim_end_s=j/15,
                        step_ns=dt,hit=dt*15<=1000000000,external_peak_cores=peak,external_max_compute_mib=other,external_high=high))
                sec=[sum(r['step_ns'][j:j+15])*1e-9 for j in range(0,m,15)]
                per_second.extend(sec)
                blocks.append(r['throughput'])
                hardware.append(r['load']['qualified'])
                lines.append(dict(series=series,envs=n,repeat=i+1,seconds=m/15,wall_s=r['wall_s'],
                     sps=r['throughput'],ready_66ms=sum(t<=1000/15 for t in ms),steps=m,seconds_ok=sum(t<=1 for t in sec),
                     p50_ms=statistics.median(ms),p95_ms=statistics.quantiles(ms,n=100,method='inclusive')[94],
                     p99_ms=statistics.quantiles(ms,n=100,method='inclusive')[98],max_ms=max(ms),
                     step_at_max=ms.index(max(ms))+1,other_cpu=cpu,other_compute_mib=mem,low_load=hardware[-1],
                     peak_cpu_sample=max(s[2]for s in trace),steps_with_background=busy,missed_with_background=overlap,
                     rss_delta_mib=sum(t['rss_end_mib']-t['rss_start_mib']for t in r['lanes'])))
            summaries.append(dict(series=series,envs=n,step_count=len(all_ms),ok=sum(v<=1000/15 for v in all_ms),
                   seconds=len(per_second),seconds_ok=sum(v<=1 for v in per_second),low_load=sum(hardware),
                   sps=statistics.median(blocks),p50_ms=statistics.median(all_ms),
                   p95_ms=statistics.quantiles(all_ms,n=100,method='inclusive')[94],
                   p99_ms=statistics.quantiles(all_ms,n=100,method='inclusive')[98],max_ms=max(all_ms),sha256=sha(f)))
    for f in sorted(raw.glob('pause-*/record.json'))+sorted(raw.glob('primed-*/record.json')):
        v=load(f)
        early=f.parent.name.startswith('primed-')
        assert v['quality']in ('studio','off')and len(v['launches'])==3
        assert f.parent.name==('primed-'if early else 'pause-')+v['quality']+'-'+('gpu'if v['gpu']else 'cpu')
        for launch,a in enumerate(v['launches'],1):
            steps=a['records']
            assert [(r['trial'],r['step'])for r in steps]==[(i,j+1)for i in range(-1,5)for j in range(15)]
            for r in steps:
                assert r['t1']>r['t0']and 0<r['physics_s']<=r['t1']-r['t0']
                overlaps=[(max(0.,min(e['t1'],r['t1'])-max(e['t0'],r['t0'])),e['gc'])for e in a['events']]
                assert [g for ms,g in overlaps if ms>0]==r['generation']
                assert abs(r['overlap_s']-sum(ms for ms,g in overlaps))<1e-9
            paid=steps[15:]
            slow=max(paid,key=lambda r:r['t1']-r['t0'])
            before=[e for e in a['events']if e['t1']<=steps[0]['t0'] and e['gc']==1]
            startup=sum(e['t1']-e['t0']for e in before)*1000
            durations=[1000*(t['t1']-t['t0'])for t in paid]
            probes.append(dict(early=early,pretrial_generation1_ms=startup,quality=v['quality'],physics='GPU'if v['gpu']else 'CPU',launch=launch,
                 repeat=slow['trial']+1,step=slow['step'],ms=1000*(slow['t1']-slow['t0']),
                 physics_ms=slow['physics_s']*1000,gc_overlap_ms=slow['overlap_s']*1000,
                 generation1=1 in slow['generation'],gen2=2 in slow['generation'],p50_ms=statistics.median(durations),
                 p95_ms=statistics.quantiles(durations,n=100,method='inclusive')[94],ok=sum(t<=1000/15 for t in durations),
                 slow_steps=sum(t['t1']-t['t0']>.1 for t in paid),sha256=sha(f)))
    if summaries:evidence['steady']=summaries
    if probes:evidence['pauses']=probes
    for name,rows in [('steady',summaries),('steady-runs',lines),('steady-steps',intervals),('pauses',probes)]:
        if rows:
            with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader();writer.writerows(rows)

def audit(raw,out,complete):
    out.mkdir(exist_ok=True,parents=True)
    evidence=dict(contact=verify_contacts(raw,complete),profile={},aggregates={},series={})
    reference_checks(raw,evidence)
    if (raw/'rgb-restarts/record.json').is_file():
        f=raw/'rgb-restarts/record.json'
        trace=load(f)
        assert trace['cutoff_mae']==10. and len(trace['runs'])==4 and trace['n']==3
        stopped=trace['before_initialization']
        assert len(stopped)==2
        for row in stopped:
            assert row['returncode'] and any('RuntimeError: not enough memory' in l for l in row['lines'])
            assert not any(l.startswith(('READY 3','TRIAL 3'))for l in row['lines'])
        first=trace['runs'][0]
        assert first['returncode'] and first['worst_sparse_mae']>=10. and any('AssertionError:'in l for l in first['lines'])
        stats=[]
        for row in trace['runs'][1:]:
            if row['returncode']:continue
            base=row['data']
            assert base['n']==3 and base['wide'] and base['quality']=='rtx-speed' and base['engine']=='isaac'and not base['gpu']
            assert len(base['rows'])==5 and base['closed']
            for r in [base['warmup'],*base['rows']]:
                assert r['images']==180 and r['worst_sparse_mae']<10 and r['min_distinct']>=12
                assert r['pose_err']<2e-6 and r['vel_err']<2e-5
            stats.append(max(r['worst_sparse_mae']for r in [base['warmup'],*base['rows']]))
        evidence['rgb_restarts']=dict(sha256=sha(f),initial_mae=first['worst_sparse_mae'],deferred=len(stopped),restarts=3,passed=len(stats),maxima=stats)
    readback(raw,out,evidence)
    readback(raw,out,evidence,True)
    lighting(raw,out,evidence)
    detail_checks(raw,out,evidence)
    sensor_checks(raw,out,evidence)
    cadence(raw,out,evidence)
    timeline_checks(raw,out,evidence)
    for folder in sorted(raw.glob('profile-*')):
        path=folder/'record.json'
        if not path.exists():continue
        d=load(path)
        rows=[r for r in d['checks']if r['camera']in ('left','right')]
        assert len(rows)==6 and set(r['step']for r in rows)=={1,8,15}
        assert all(r['shape']==[800,1280,3]for r in rows)
        assert all(r['correlation']>.9 and r['mae']<10 for r in rows)
        assert min(d['distinct'].values())>=12
        assert d['profile']['rgb_set_bytes']==15129600
        assert all(r['backprojection_max_px']<1e-8 for r in d['profile']['camera'].values())
        evidence['profile'][folder.name]=dict(sha256=sha(path),side_frames=6,
            position_shift_max_per_axis_px=worst(x for r in rows for x in r['shift_xy_px']),
            mae_mean=statistics.mean(r['mae']for r in rows),correlation_min=min(r['correlation']for r in rows))
    if (out/'data.json').is_file():
        data=load(out/'data.json')
        manifest=load(out/'manifest.json')
        for path,h in manifest.items():assert sha(raw/path)==h
        def csvrows(path):
            with path.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
        points=csvrows(out/'summary.csv');trials=csvrows(out/'runs.csv')
        assert len(manifest)==len(points)==data['points']and len(trials)==data['runs']
        ix={(a['series'],int(a['envs'])):a for a in points}
        bytrial={(a['series'],int(a['envs']),int(a['repeat'])):a for a in trials}
        assert len(ix)==len(points) and len(bytrial)==len(trials)
        expected={(name,n) for name,(_,_,_,counts,_)in CASES.items() for n in counts}
        observed=set(ix)
        assert not observed-expected,sorted(observed-expected)
        if complete:
            assert observed==expected,sorted(expected-observed)
            assert set(evidence['profile'])=={'profile-mujoco-studio','profile-isaac-studio','profile-mujoco-mj','profile-isaac-rtx-speed'}
        totals=dict(simulated_seconds=0,rgb_frames=0,bytes_rgb=0,runs=0,points=0)
        for k,meta in data['series'].items():
            values=meta['values']
            assert len(values)==len(set(r['envs']for r in values))
            for r in values:
                n=r['envs']
                src=load(raw/k/f'{n}.json')
                rec=ix[k,n]
                if complete:assert r['repeats']==CASES[k][-1],(k,n,r['repeats'])
                assert r['repeats']==len(src['rows'])
                elapsed=[a['sec'] for a in src['rows']]
                # Reconstruct the rate solely from independently stored wall times.
                rate=n/statistics.median(elapsed)
                timings={'sps':rate,'per_env':rate/n,'seconds_per_sim_second':n/rate,
                         'step_ms':1000*n/(15*rate),'slow':n/max(elapsed),'fast':n/min(elapsed),
                         'images_s':60*rate if r['render']!='off' else 0}
                for key,val in timings.items():
                    assert abs(val-r[key])<=1.e-7 and abs(val-float(rec[key]))<=1.e-7,(k,n,key)
                for i,dt in enumerate(elapsed):
                    trial=bytrial[k,n,i+1]
                    assert abs(float(trial['wall_s'])-dt)<1.e-7 and abs(float(trial['sim_s_per_s'])-n/dt)<1.e-7
                if 'memory' in src and r['interface']=='tensor':
                    assert src['memory'][0]['board_mib']>0
                totals['points']+=1
                totals['simulated_seconds']+=n*len(elapsed)
                totals['runs']+=len(elapsed)
                totals['rgb_frames']+=r['images_measured']
                totals['bytes_rgb']+=r['bytes_per_set']*n*15*len(elapsed)
            best=max(values,key=lambda r:r['sps'])
            up=[r['envs']for r in values if r['per_env']>=1]
            stable=[r['envs']for r in values if r['slow']>=r['envs']]
            evidence['series'][k]=dict(counts=[r['envs'] for r in values],
                 best_measured_n=best['envs'],median_at_best=best['sps'],largest_realtime_by_median=max(up,default=0),
                 largest_realtime_all_blocks=max(stable,default=0))
        assert all(data[k]==v for k,v in totals.items()if k in data)
        if (raw/'selection.json').is_file():
            selection=load(raw/'selection.json')
            evidence['load_audit']=validate_load(raw,selection)
            accepted=[r for r in selection['attempts']if r['selected']]
            assert len(accepted)==len({r['key']for r in accepted})
            for a in accepted:
                assert a['sha256']==manifest[a['key']]
                if a['first_sha256']:assert sha(raw/'first'/a['key'])==a['first_sha256']
                assert a['load']['qualified'] and a['load']['other_cores_max_block']<=.75
                assert 0<=a['load']['other_compute_mib_max']<=2304
            if accepted:
                rerun=csvrows(out/'retested.csv')
                assert len(rerun)==len(accepted)
                for r in rerun:
                    assert abs(float(r['selected_sps'])-float(ix[r['series'],int(r['envs'])]['sps']))<1e-7
            evidence['comparable_load']=dict(controlled_remeasurements=len(accepted),
                attempts=len(selection['attempts']),policy=selection['policy'],selection_sha256=sha(raw/'selection.json'))
        if (raw/'setup/record.json').exists():
            hw=load(raw/'setup/record.json')
            assert len(hw['streams'])==3
            for record in hw['streams'].values():
                assert set(record)=={'left','right','wrist','shoulder_down'}
                for cam,row in record.items():
                    assert (row['width'],row['height'])=={'wrist':(1280,720),'shoulder_down':(1920,1080)}.get(cam,(640,480))
                    assert row['r_frame_rate']=='15/1'
                    if 'capture_profile'in row:
                        assert row['capture_profile']==[row['width'],row['height'],5 if cam in ('left','right')else 15]
                        assert row['arrivals']+row['duplicate_writes']==row['written_frames']
            evidence['streams_checked']=12
            if 'live'in hw:
                nr=0
                for rows in hw['live']['recordings'].values():
                    assert set(rows)=={'left','right'}
                    for k,v in rows.items():
                        assert v['capture_profile']==[1280,800,15] and v['rotated_180']
                        assert v['serial']=={'left':'333422301701','right':'341522301364'}[k]
                        assert v['arrivals']+v['duplicate_writes']==v['written_frames']
                        assert v['r_frame_rate']=='15/1' and (v['width'],v['height'])==(1280,800)
                        nr+=1
                evidence['new_streams_checked']=nr
        evidence['aggregates']=totals
        evidence['complete']=observed==expected and set(PUSH)==set(evidence['contact']) and len(evidence['profile'])==4
        evidence['missing']=sorted(expected-observed)
        evidence['manifest_sha256']=sha(out/'manifest.json')
    if complete:
        assert evidence['complete']
        if (raw/'selection.json').is_file():
            from cadence import COUNTS
            from steady import SELECT,PREPARED
            assert len(evidence['cadence'])==sum(map(len,COUNTS.values()))
            base=[t for t in evidence['steady']if not t['series'].startswith('recheck')]
            assert len(base)==sum(map(len,{**SELECT,**PREPARED}.values()))
            done={(t['series'],t['envs'])for t in evidence['steady']}
            for t in evidence['steady']:
                if t['low_load']==3:continue
                key=t['series'];nexttry=1
                if key.startswith('recheck'):
                    tag,key=key.split('-',1);nexttry=int(tag.removeprefix('recheck'))+1
                if nexttry<=3:assert (f'recheck{nexttry}-'+key,t['envs'])in done
            assert len(evidence['readback_clean'])==len(evidence['readback'])==4
            assert len(evidence['lens'])==len(evidence['reference'])==len(evidence['detail'])==4
            assert len(evidence['cycles'])==2 and len(evidence['pauses'])==24
            assert {(r['quality'],r['physics'],r['early'],r['launch'])for r in evidence['pauses']}=={(q,dev,early,i)for q in ['off','studio']for dev in ['CPU','GPU']for early in [False,True]for i in [1,2,3]}
            assert evidence['light']['videos']==40 and evidence['light']['photos']==49
            assert evidence['rgb_restarts']['restarts']==3 and evidence['load_audit']['checked_repeats']>0
            assert evidence['streams_checked']==12 and evidence['new_streams_checked']==8
    (out/'checks.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False,allow_nan=False))
    print('Verified',evidence['aggregates'],'contact tests',len(evidence['contact']),'profiles',len(evidence['profile']))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('raw',type=Path)
    a.add_argument('out',type=Path)
    a.add_argument('--complete',action='store_true')
    args=a.parse_args()
    audit(args.raw,args.out,args.complete)

