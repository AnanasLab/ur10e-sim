"""Render every indexed exposure. Clock wall time between a shared start and last finished worker."""
from source6 import *
import os, gc, multiprocessing as mp, traceback, subprocess as sp, argparse, psutil, ctypes as ct, queue
from time import perf_counter as clk
from pathlib import Path
class Proc(ct.Structure):
    _fields_=[('pid',ct.c_uint),('mem',ct.c_ulonglong),('gid',ct.c_uint),('cid',ct.c_uint)]
class Usage(ct.Structure):
    _fields_=[('gpu',ct.c_uint),('dram',ct.c_uint)]
class Watch:
    def __init__(self):
        self.lib=ct.CDLL('libnvidia-ml.so.1')
        assert self.lib.nvmlInit_v2()==0
        self.g=ct.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.g))==0
        self.previous=None;self.data=[];self.read()
    def read(self):
        parents={};ticks={}
        for p in psutil.process_iter(['pid','ppid','cpu_times']):
            v=p.info;pid=v['pid']
            parents[pid]=v['ppid']
            t=v['cpu_times']
            if t:ticks[pid]=t.user+t.system
        me=os.getpid()
        def own(pid):
            for _ in range(16):
                if pid==me:return True
                pid=parents.get(pid)
                if not pid:return False
            return False
        obs=Usage();mem=(ct.c_ulonglong*3)()
        assert self.lib.nvmlDeviceGetUtilizationRates(self.g,ct.byref(obs))==0
        assert self.lib.nvmlDeviceGetMemoryInfo(self.g,ct.byref(mem))==0
        count=ct.c_uint(256);entries=(Proc*256)()
        assert self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.g,ct.byref(count),entries)==0
        other=sum(x.mem for x in entries[:count.value] if not own(x.pid))//1048576
        now=clk()
        if self.previous is not None:
            t0,orig=self.previous
            core=[0.,0.]
            for p,v in ticks.items():
                core[int(own(p))]+=max(0.,v-orig.get(p,v))/(now-t0)
            self.data.append([now,obs.gpu,mem[2]//1048576,other,*core])
        self.previous=now,ticks
def one(cfg,event,sink):
    opened=False
    try:
        from scene6 import Rig,Reference,cv
        from pixels import Movie,Masks,rgb_hash,compare
        k=cfg['camera'];a=cfg['start'];b=cfg['end'];mode=cfg['codec']
        tag=cfg['tag'];p=Path(cfg['directory'])/tag
        with_mask=mode!='rgb'
        rig=Rig(k,cfg['track'],masks=with_mask)
        assert '5090'in rig.dev.driver
        if with_mask:
            camera=Reference(k)
            out=Movie(k,p.with_suffix('.mp4'),mode)
            labels=Masks(p.with_suffix('.zst'),k)
        else:out=labels=camera=None
        opened=True
        stats=np.zeros((b-a,12,6),'i8')
        checks=np.zeros((b-a,4),'u8')
        measures=np.zeros((b-a,6),'f8')
        warm=cfg['warm']
        for i in range(warm):
            im=rig.frame((a+73*i)%N)
            if with_mask:rig.labels()
        gc.collect();gc.disable()
        sink.put(('ready',tag,clk()))
        if not event.wait(timeout=450.):raise TimeoutError('Barrier')
        t0=clk()
        for i,fr in enumerate(range(a,b)):
            prev=clk()
            im=rig.frame(fr);t=clk()
            checks[i,0]=rgb_hash(im);h=clk()
            measures[i,0:2]=(t-prev,h-t)
            if with_mask:
                mask=rig.labels()
                j=clk()
                real=camera.read(fr)
                u=clk()
                stats[i]=compare(im,real,mask)
                checks[i,1]=rgb_hash(real)
                checks[i,2:]=labels.save(mask)
                v=clk()
                out.add(im)
                measures[i,2:5]=(j-h,u-j,v-u)
            measures[i,5]=clk()-prev
            if (i+1)%1200==0:sink.put(('progress',tag,i+1))
        tlast=clk()
        if with_mask:
            labels.close();out.close();camera.close()
            assert out.n==b-a
        ready=clk()
        np.savez(p.with_suffix('.npz'),metrics=stats if with_mask else np.array([]),checks=checks,seconds=measures)
        saved=clk()
        sink.put(('done',tag,dict(**cfg,t0=t0,tlast=tlast,ready=ready,saved=saved,driver=rig.dev.driver,
                                    seconds=ready-t0,p50_p95_ms=np.percentile(measures,[50,95],axis=0)*1000)))
    except BaseException:
        sink.put(('error',cfg['tag'],traceback.format_exc()))
    finally:
        if opened:rig.close()
def plan(opts):
    n=opts.n;total=opts.nframes
    out=Path(opts.out)
    assert 0<total<=N and 0<=opts.offset<=N-total
    for k,div in zip(cams,n):
        for j in range(div):
            yield dict(camera=k,start=opts.offset+(total*j)//div,end=opts.offset+(total*(j+1))//div,
                       codec=opts.codec,tag=f'{k}-{j:02}',directory=str(out),track=opts.track,warm=opts.warm)
def combine(name,rows,parent):
    rows=sorted(rows,key=lambda r:r['start'])
    k=rows[0]['camera']
    assert all(l['end']==r['start']for l,r in zip(rows,rows[1:]))
    assert all(r['camera']==k for r in rows)
    file=parent/(k+'.concat')
    file.write_text(''.join("file '"+r['tag']+".mp4'\n"for r in rows))
    target=parent/(k+'.mp4')
    if len(rows)==1:target.hardlink_to(parent/(rows[0]['tag']+'.mp4'))
    else:
        # Preserve integral 1/15 slots across arbitrary section lengths.
        # Millisecond-rounded segment durations can otherwise accumulate drift.
        import av
        with av.open(str(target),'w',options={'movflags':'+faststart'})as dest:
            out=None
            for row in rows:
                with av.open(str(parent/(row['tag']+'.mp4')))as clip:
                    v=clip.streams.video[0];unit=int(1/v.time_base/FPS)
                    assert v.start_time==0 and unit*v.time_base*FPS==1
                    if out is None:out=dest.add_stream_from_template(v);profile=v.codec_context.extradata
                    assert v.codec_context.extradata==profile
                    shift=(row['start']-rows[0]['start'])*unit
                    count=0
                    for packet in clip.demux(v):
                        if packet.dts is None:continue
                        assert packet.pts%unit==packet.dts%unit==0
                        packet.pts+=shift;packet.dts+=shift;packet.stream=out
                        dest.mux(packet);count+=1
                    assert count==row['end']-row['start']
    probe=json.loads(sp.check_output(['ffprobe','-v','error','-show_entries','stream=nb_frames,width,height,codec_name,pix_fmt,duration,r_frame_rate,start_time,avg_frame_rate','-of','json',str(target)]))['streams'][0]
    n=rows[-1]['end']-rows[0]['start']
    assert int(probe['nb_frames'])==n and (probe['width'],probe['height'])==sizes[k] and abs(float(probe['duration'])-n/15)<.002,(probe,n)
    assert probe['r_frame_rate']=='15/1' and probe['codec_name']=='h264'
    return dict(**probe,file=target.name,bytes=target.stat().st_size)
def campaign(opts):
    launch=clk()
    p=Path(opts.out);p.mkdir(parents=True,exist_ok=False)
    work=list(plan(opts))
    ctx=mp.get_context('spawn')
    event=ctx.Event();sink=ctx.Queue()
    children=[ctx.Process(target=one,args=(c,event,sink)) for c in work]
    watch=Watch()
    print('START',str(p),opts.n,opts.codec,opts.nframes,flush=True)
    write(p/'params.json',vars(opts))
    t0=None
    counter={};got=set();done={};prev=0.;tprev=clk()
    try:
        for w in children:w.start()
        while len(done)<len(work):
            if clk()-watch.previous[0]>.95:watch.read()
            if clk()-launch>opts.limit:raise TimeoutError('Run')
            try:action,tag,q=sink.get(timeout=.49)
            except queue.Empty:
                if any(w.exitcode not in (None,0) for w in children):raise RuntimeError('Worker interrupted')
                continue
            if action=='error':raise RuntimeError(tag+'\n'+q)
            if action=='ready':
                got.add(tag)
                if len(got)==len(work):
                    watch.read()
                    print('READY',round(clk()-launch,3),'s',flush=True)
                    t0=clk()
                    event.set()
            elif action=='done':
                done[tag]=q;counter[tag]=q['end']-q['start']
            elif action=='progress':counter[tag]=q
            if t0 and clk()-tprev>25:
                print('Rendered at least',sum(counter.values()),'of',4*opts.nframes,'views in',round(clk()-t0,2),'s',flush=True)
                tprev=clk()
        after=clk();watch.read()
        last=max(r['ready'] for r in done.values())
        end_rgb=max(r['tlast']for r in done.values())
        rows=sorted(done.values(),key=lambda r:r['tag'])
        videos={}
        if opts.codec!='rgb':
            for k in cams:
                videos[k]=combine(k,[x for x in rows if x['camera']==k],p)
        finished=clk()
        d=np.array(watch.data)
        np.savetxt(p/'load.csv',d,delimiter=',',fmt='%.4f',header='clock,gpu_pct,gpu_mib,external_compute_mib,external_cores,own_cores',comments='')
        d=d[(d[:,0]>=t0)&(d[:,0]<=last+1.)]
        summary=dict(seconds=last-t0,all_ready=finished-t0,cold=finished-launch,init=t0-launch,
                    wall_start=t0,wall_finish=finished,first_launch=launch,virtual_seconds=opts.nframes/15,
                    last_pixel_elapsed=end_rgb-t0,run=vars(opts),workers=rows,video=videos,
                    load_med=np.median(d,axis=0)if len(d)else None,load_max=d.max(axis=0)if len(d)else None,
                    active_s={k:max(x['ready'] for x in rows if x['camera']==k)-t0 for k in cams})
        write(p/'report.json',summary)
        print('RESULT',str(p),round(last-t0,4),'s',round(opts.nframes/(last-t0),2),'sets/s',
              'timed incl mux',round(finished-t0,3),'cold',round(finished-launch,3),
              'streams',np.round(list(summary['active_s'].values()),1),'gpu% and memory, external gpu, cpu, own',
              np.median(d[:,1:],axis=0).round(1)if len(d)else '-',flush=True)
        return summary
    finally:
        for w in children:
            if w.pid is None:continue
            if len(done)<len(work) and w.is_alive():w.terminate()
        for w in children:
            if w.pid is None:continue
            w.join(8)
            if w.is_alive():w.kill();w.join()
        sink.close()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out');ap.add_argument('--n',type=int,nargs=4,default=[3,4,3,3])
    ap.add_argument('--codec',default='rgb')
    ap.add_argument('--nframes',type=int,default=N)
    ap.add_argument('--offset',type=int,default=0)
    ap.add_argument('--warm',type=int,default=10)
    ap.add_argument('--limit',type=int,default=5400)
    ap.add_argument('--track',default='path')
    opts=ap.parse_args()
    campaign(opts)

