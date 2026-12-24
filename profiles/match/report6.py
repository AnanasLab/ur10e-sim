"""Report before any display scaling or output H.264 encoding."""
from index6 import *
import csv,gzip,sys,statistics as st, base64
def table(file,rows):
    with file.open('w',newline='',encoding='utf-8-sig') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
def partition(data):
    return {'total':aggregate(data),**{k:aggregate(data[i])for i,k in enumerate(cams)}}
def short(x):
    return {g:round(x[g]['mae'],4)if x[g]['pixels'] else None for g in groups}
def time_report(b):
    r=b.report
    a=np.loadtxt(b.base/'load.csv',delimiter=',',skiprows=1)
    a=a[(a[:,0]>=r['wall_start'])&(a[:,0]<=r['wall_finish']+.1)]
    k=len(a)
    return dict(wall=r['seconds'],finished=r['all_ready'],cold=r['cold'],setup=r['init'],
        gpu_pct=round(np.mean(a[:,1]),4),vram=int(a[:,2].max()),external_cuda_mib=int(a[:,3].max()),
        host_other_med=float(np.median(a[:,4])),host_other_p95=float(np.percentile(a[:,4],95)),host_other_max=float(a[:,4].max()),
        fps=b.n/r['seconds'],vs=b.n/(r['seconds']*15),observations=k,counts=r['run']['n'],device=r['workers'][0]['driver'],
        codec=r['run']['codec'],warm=r['run']['warm'],id=str(b.base))
def export(out,raw,pure):
    out.mkdir(exist_ok=True,parents=True)
    count=raw.all('metrics')
    assert (raw.offset,raw.n)==(0,25870)
    assert count.shape==(4,N,12,6)
    for i,k in enumerate(cams):
        size=sizes[k][0]*sizes[k][1]
        assert (count[i,:,:,0].sum(1)==size).all()
        assert np.min(count[i,:,:,:3])>=0
        assert (count[i,:,:,1]<=count[i,:,:,0]*765).all()
        expected=raw.read(k,'checks')
        assert np.all(expected[:,:2]>0)
    data=load(Path(raw.report['run']['track'])/'trace.json')
    sessions=data['diagnostics']
    steps=data['moves']
    assert len(steps)==50 and steps[0]['start']==0 and len(sessions)==3 and len(set(m['ply']for m in steps))==50
    assert [(m['start'],m['end'],m['uci'])for m in steps]==[(m['start'],m['end'],m['uci'])for m in e['segments']if m['uci']]
    assert all(m['end']==v['start']for m,v in zip(e['segments'],e['segments'][1:]))
    assert sum(len(m['moves'])for m in steps)==61
    metrics=partition(count)
    for q,m in metrics.items():
        a=m['all'];f=m['work'];b=m['background']
        for field in ('pixels','absolute','squared'):assert a[field]==f[field]+b[field]
        print(q,*(round(m[n]['mae'],4) for n in ['all','work','background','chess','pieces','robot']),a['pixels'],round(f['pixels']/a['pixels'],3),flush=True)
    assert metrics['total']['all']['pixels']==N*sum(w*h for k in cams for w,h in [sizes[k]])
    result=dict(aggregate=metrics,sessions=[],segments=[],frame_weighting='one native pixel per encoded input slot, average of three absolute channel differences')
    for v in sessions:
        result['sessions'].append(partition(count[:,v['start']:v['end']]))
    for m in e['segments']:
        r=partition(count[:,m['start']:m['end']]);result['segments'].append(r)
        if m['ply']<=50:steps[m['ply']-1]['errors']={k:short(g)for k,g in r.items()}
    label=['total',*cams]
    rows=[]
    def add(key,value):
        for k in label:
            for group,x in value[k].items():
                rows.append(dict(period=key,camera=k,group=group,pixels=x['pixels'],absolute=x['absolute'],squared=x['squared'],mae=x['mae'],rmse=x['rmse'],
                                 bias_r=x['bias'][0] if x['bias']else None,bias_g=x['bias'][1]if x['bias']else None,bias_b=x['bias'][2]if x['bias']else None))
    add('all',metrics)
    for i,M in enumerate(result['sessions']):add(f'session-{i+1}',M)
    for i,M in enumerate(result['segments']):add(f'ply-{i+1}'if i<50 else 'finish',M)
    table(out/'areas.csv',rows)
    table(out/'moves.csv',[dict(ply=m['ply'],notation=m['san'],uci=m['uci'],start_frame=m['start'],end_exclusive=m['end'],
                 segment_s=m['duration_s'],confirm_to_done_s=m['active_s'],planned_to_done_s=m['completed_s'],transfers=len(m['moves']),path_m=m['path_m'],
                 grip_to_release_s=sum((v['release']-v['lift'])/FPS for v in m['moves']),clock_min=m['button'],clock_ack=m['press'],fen=m['fen'],
                 **{'mae_'+k:z for k,z in m['errors']['total'].items()})for m in steps])
    quant=['all','work','background','chess','robot']
    qlabels=['total',*cams]
    preview=np.empty((len(qlabels),N,len(quant)),dtype='<u2')
    game=np.concatenate([np.full(s['end']-s['start'],s['ply'])for s in e['segments']])
    ix=np.concatenate([np.full(v['end']-v['start'],v['session'])for v in sessions])
    with gzip.open(out/'frames.csv.gz','wt',newline='',encoding='utf-8')as f:
        w=csv.writer(f)
        w.writerow(['camera','frame','session','source_frame','capture_arrival_s','estimated_exposure_s','ply','pts_s']+[s+'_'+t for s in quant for t in ('pixels','sum_abs','mae')])
        for j,k in enumerate(qlabels):
            arr=count.sum(0)if j==0 else count[j-1]
            cols=[]
            for g,s in enumerate(quant):
                tot=arr[:,list(groups[s]),:].sum(axis=1)
                area=tot[:,0];err=tot[:,1]
                a=err/np.maximum(1,3*area)
                preview[j,:,g]=np.where(area>0,np.rint(a*100),65535)
                cols.extend([area,err,np.where(area>0,a.round(7),-1)])
            if not j:continue
            t=np.load(Path(raw.report['run']['track'])/(k+'-timing.npy'))[:,0]
            for i,row in enumerate(zip(*cols)):
                si=int(ix[i]);v=sessions[si]
                w.writerow([k,i,si+1,i-v['start']+v['source_bounds'][0],round(t[i]+data['delay'][k]/1000,8),round(t[i],8),int(game[i]),round(i/FPS,8),*(''if v==-1 else v for v in row)])
    write(out/'areas.json',result)
    summary=dict(duration=N/15,edited=(steps[-1]['end']-steps[0]['start'])/15,pause=[y['origin_utc']-x['end_utc']for x,y in zip(sessions,sessions[1:])],
                 clock_span=sessions[-1]['end_utc']-sessions[0]['origin_utc'],median=st.median(m['duration_s']for m in steps),
                 mean=st.mean(m['duration_s']for m in steps),avg_execution=st.mean(m['active_s']for m in steps),
                 total_path_m=sum(m['path_m']for m in steps),transfers=sum(len(m['moves'])for m in steps),captures=sum('x'in m['san']for m in steps),
                 castles=sum('O-O'in m['san']for m in steps),telemetry=sum(v['telemetry']for v in sessions),held_out=sum(v['held_out']for v in sessions))
    on=[time_report(b)for b in pure]
    prod=time_report(raw)
    for b in pure:
        assert b.n==raw.n and b.offset==0
    for b in [*pure,raw]:
        assert b.report['run']['track']==raw.report['run']['track'] and b.report['wall_finish']>b.report['wall_start']
        b.read('wrist','seconds')
    timers=dict(rgb=on,production=prod,median=st.median(r['wall'] for r in on),median_cold=st.median(r['cold']for r in on))
    timers['median_fps']=N/timers['median'];timers['times_realtime']=timers['median_fps']/15
    table(out/'time.csv',on+[prod])
    print('time',timers['median'],timers['median_cold'],prod['finished'],prod['cold'],flush=True)
    print('stats',summary,flush=True)
    small=[{k:v[k]for k in ('source','session','start','end','source_bounds','first_ply','last_ply','held_out_tcp_mm','repeats','moving_max_dt_ms','telemetry')}for v in sessions]
    info=dict(title='Game 6',version=1,n=N,hz=FPS,scopes=qlabels,series=quant,resolution={k:sizes[k]for k in cams},
        steps=steps,overall=metrics,parts=small,partStats=[{k:short(v)for k,v in s.items()}for s in result['sessions']],
        endStats={k:short(v)for k,v in result['segments'][-1].items()},summary=summary,render=timers,lag=data['delay'],
        videos=raw.report['video'])
    write(out/'data.json',info)
    js='window.GAME6='+json.dumps(info,separators=(',',':'),ensure_ascii=False,allow_nan=False)+';\n'
    js+='window.GAMEFRAMES="'+base64.b64encode(preview).decode()+'";\n'
    (out/'numbers.js').write_text(js)
    print('done',len(js),flush=True)
if __name__=='__main__':export(Path(sys.argv[1]),Batch(sys.argv[2]),[Batch(x)for x in sys.argv[3:]])

