"""Offline reconstruction of Game 6. Never opens a camera or robot connection."""
from source6 import *
from sorbonne.model import SCENE, RIG, fk, last, mat, TABLE, objects, Config
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicHermiteSpline
from tools.scenarios import pose_for
import collections, math, os
S0="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
def fen(f):
    m={}
    for n,line in enumerate(f.split()[0].split('/')):
        j=0
        for c in line:
            if c.isnumeric():j+=int(c)
            else:
                m[chr(97+j)+str(8-n)]=c;j+=1
        assert j==8
    return m
ids=fen(S0)
order=sorted(ids)
def median_t(m):
    m=np.stack(m)
    H=np.eye(4)
    H[:3,:3]=Rotation.from_matrix(m[:,:3,:3]).mean().as_matrix()
    H[:3,3]=np.median(m[:,:3,3],axis=0)
    return H
def stat(x):return np.percentile(x,[0,50,95,100])
def matrix(p,angle):
    return mat(p,Rotation.from_euler('z',angle).as_quat())
def get_pose(B,dest,points,default,name):
    # Constant pose between consecutive arrivals/departures at a square.
    # Reject unrelated off-board detections. Each flight has its own two endpoints.
    if points:
        x=np.array(points)
        xy=np.median(x[:,:2],axis=0)
        # Knight yaw is identifiable. Use a circular median around the observed mode.
        center=np.angle(np.exp(1j*x[:,2]).sum())
        yaw=center+np.median(np.angle(np.exp(1j*(x[:,2]-center))))
    else:
        xy=default[:2];yaw=default[2]
    if ids[name].lower()!='n':yaw=default[2]
    return B@matrix([*xy,.00005+(-.0301 if dest.startswith('bin') else 0.)],yaw)
def samples(a,z):
    rec=[p for p in a if p['event']=='telemetry']
    tt=np.array([p['time']-z for p in rec])
    us0=rec[0]['us']
    X=np.array([p['us']-us0 for p in rec])*1e-6
    c,d=np.polyfit(X,tt,1)
    t=c*X+d
    assert np.all(np.diff(t)>0)
    q=np.array([p['q'] for p in rec])
    v=np.array([p['v'] for p in rec])
    tcp=np.array([p['tcp'] for p in rec])
    sim=fk(q,218)['tcp']
    e0=1e3*np.linalg.norm(tcp[:,:3]-sim[:,:3,3],axis=1)
    delta_t=np.diff(t)
    delta_q=np.linalg.norm(np.diff(q,axis=0),axis=1)
    move=delta_q>.0007
    assert delta_t[move].max()<.14 and np.all(np.isfinite(v))
    v1=v.copy()
    # Never extrapolate velocities through the pauses between controller requests.
    gaps=np.nonzero(delta_t>.30)[0]
    v1[gaps]=0
    v1[gaps+1]=0
    herm=CubicHermiteSpline(t,q,v1)
    def angles(ts):return herm(np.clip(ts,t[0],t[-1]))
    # Leave one interior encoder reading out at a time to check interpolation.
    pick=np.where((delta_t[1:]<.14)&(delta_t[:-1]<.14)&(move[1:]|move[:-1]))[0]+1
    span=(t[pick+1]-t[pick-1])[:,None]
    u=(t[pick]-t[pick-1])[:,None]/span
    hold=(q[pick-1]*(2*u**3-3*u**2+1)+q[pick+1]*(-2*u**3+3*u**2)
          +span*(v[pick-1]*(u**3-2*u**2+u)+v[pick+1]*(u**3-u**2)))
    held=1e3*np.linalg.norm(fk(hold,218)['tcp'][:,:3,3]-tcp[pick,:3],axis=1)
    gg=[]
    for x in a:
        if 'POS' in x:
            stamp=c*(x['us']-us0)*1e-6+d if 'us'in x else x['time']-z
            gg.append((stamp,x['POS']))
        if x['event']=='close_command'and gg:
            gg.append((c*(x['us']-us0)*1e-6+d,gg[-1][1]))
    gg=sorted(gg)
    def jaw(ts):return np.interp(ts,*zip(*gg))
    summary=dict(telemetry=len(q),encoders_s=[t[0],t[-1]],controller_scale=c,time_residual_ms=stat(abs(t-tt)*1000),
                moving_max_dt_ms=max(delta_t[move])*1000,missing_over_300ms=len(gaps),
                max_gap_motion_mrad=max(delta_q[gaps])*1e3,forward_tcp_mm=stat(e0),held_out=len(held),held_out_tcp_mm=stat(held),
                jaw_samples=len(gg),pos_range=stat([p[1]for p in gg]))
    return angles,jaw,summary
def snapshot(m,r,i):
    a=jl(r/'events.jsonl')
    b=jl(m/'moves.jsonl')
    z=domain(m)
    for v in a:v['t']=v['time']-z
    done=[s for s in b if s['event']=='ply' and s['status']=='executed']
    shots=sorted(r.glob('[0-9]*.json'))
    assert len(shots)==len(done)+1
    ss=[load(f)for f in shots]
    qs=[s for s in b if s['event']=='snapshot']
    assert len(qs)==len(ss)
    assert max(abs(int(f.stem)*1e-9-s['time'])for f,s in zip(shots,qs))<.3
    data=[pose_for(dict(s,stock=[]))for s in ss]
    B=median_t([x['board']for x in data])
    C=median_t([x['clock']for x in data])@mat([0,0,.020])
    return a,b,z,ss,done,B,C,shots
def operations(san,uci,board):
    src,dst=uci[:2],uci[2:4]
    if 'O-O' in san:
        return [(src,dst),('a'+src[1],'d'+src[1]) if 'O-O-O'in san else ('h'+src[1],'f'+src[1])]
    if 'x'in san:
        assert dst in board
        return [(dst,'bin'+board[dst]),(src,dst)]
    return [(src,dst)]
def assemble(i,base,start,stock,delay):
    m,r=src[i],runs[i]
    lo,hi=e['ranges'][i];n=hi-lo
    a,b,z,ss,done,B,C,shots=snapshot(m,r,i)
    states,jaw,diag=samples(a,z)
    times,bound=stamps(m)
    newtime=np.stack([times[k][lo:hi]-delay[k]/1000 for k in cams])
    assert np.all(np.diff(newtime,axis=1)>=0)
    def f(t):return int(round(t*FPS)+base-lo)
    def st(x):return float(x['video_s'])
    # Segments are exactly the movie edit. Restarted work is counted only once.
    prior=done[0]['ply']-1
    first=e['segments'][prior-1]['fen'] if prior else S0
    board=dict(start)
    assert {k:ids[v]for k,v in start.items()}==fen(first)
    def photo(obs):
        return [obs['x'],obs['y'],obs.get('yaw',0.)]
    current={}
    rests=[]
    shots_audit=[]
    def rest(name,dest,default):
        record=dict(id=name,square=dest,points=[],default=default)
        assert name not in current
        current[name]=record
        rests.append(record)
    for dest,name in start.items():rest(name,dest,photo(ss[0]['pieces'][dest]))
    for name,pos in stock.items():rest(name,'bin'+name,pos)
    def observe(j):
        state=ss[j]
        assert state['pressed']==('left' if (prior+j)%2 else 'right')
        diffs=[]
        for name,item in current.items():
            sq=item['square']
            if sq.startswith('bin'):
                plist=[p for p in state['stock']if p['symbol']==ids[name]]
                dist=lambda p:np.linalg.norm(np.array(photo(p)[:2])-item['default'][:2])
                if not plist or min(map(dist,plist))>.018:continue
                p=min(plist,key=dist)
            else:
                p=state['pieces'].get(sq)
                if not p or ids[name]!=p['symbol']:
                    diffs.append((sq,ids[name],p['symbol']if p else None));continue
            item['points'].append(photo(p))
        shots_audit.append(dict(after=prior+j,count=len(state['pieces']),expected=len(board),diff=diffs,observed=shots[j].name,
             extra_squares=sorted(set(state['pieces'])-set(board)),pressed=state['pressed']))
    observe(0)
    active=[];moves=[];buttons=[]
    previous_end=-np.inf
    for j,ev in enumerate(done):
        ply=ev['ply'];seg=e['segments'][ply-1].copy()
        assert seg['end']==f(st(ev))
        announce=next(x for x in b if x['event']=='ply' and x.get('status')=='planned' and x['ply']==ply)
        assert seg['uci']==announce['move']
        assert fen(announce['fen'])=={k:ids[v]for k,v in board.items()}
        cp=next(x for x in a if x['event']=='confirmed' and previous_end<x['t']<st(ev))
        prev=st(ev);previous_end=prev
        plan=load(r/f'{ply:03}.plan')
        cmds=[x for x in a if cp['t']<x['t']<prev+.015]
        steps=[v for v in cmds if v['event']=='move']
        assert [x['phase'] for x in steps]==[edge['phase']for item in plan for edge in item['edges']]
        flights=[u for u in steps if u['phase']=='place']
        ops=operations(seg['san'],seg['uci'],board)
        assert len(flights)==len(plan)-1==len(ops)==cp['transfers'],(ply,len(flights),len(plan),len(ops),cp)
        motion=[]
        for edge,pair,pl in zip(flights,ops,plan[:-1]):
            before,after=pair
            assert after not in board
            name=board.pop(before)
            job=pl['job']
            assert job['symbol']==ids[name] and job['kind']=='transfer'
            assert (job['dz']<0)==after.startswith('bin')
            old=current.pop(name)
            if ids[name].lower()=='n':old['approach_yaw']=job['yaw']+np.deg2rad(job['axis_deg'])
            old['turn']=np.deg2rad(job['turn_deg'])
            xy=(np.linalg.inv(ss[j]['B'])@np.r_[job['dst'],1])[:2]
            default=[*xy,old['default'][2]+np.deg2rad(job['turn_deg'])]
            rest(name,after,default)
            arrived=current[name]
            if after.startswith('bin'):stock[name]=default
            else:board[after]=name
            t1=edge['t']
            reach=next(x for x in steps[::-1]if x['phase']=='lower' and x['t']<t1)
            hold=next(x for x in cmds[::-1]if x['event']=='jaw' and x['t']<t1)
            letgo=next(x for x in cmds if x['event']=='jaw'and x['t']>t1)
            assert hold['OBJ']==2 and letgo['OBJ']==3
            t2=next(x['t'] for x in cmds if x['event']=='gripper' and x['t']>t1)
            assert t1<t2<letgo['t']
            active.append((name,t1,t2,old,arrived,ply))
            motion.append(dict(source=before,target=None if after.startswith('bin')else after,piece=ids[name],id=name,
                           approach=f(reach['t']),lift=f(t1),land=f(t2),release=f(letgo['t']),held_pos=hold['POS'],
                           transfer_s=t2-t1,transport_mm=float(np.linalg.norm(np.array(job['dst'])-job['src'])*1000)))
        assert {k:ids[v]for k,v in board.items()}==fen(ev['fen'])
        observe(j+1)
        p0=next(x['t']for x in steps if x['phase']=='press')
        ack=next(x['t']for x in cmds if x['event']=='press')
        assert f(ack)==seg['press']
        pt=np.arange(p0,ack,.0025)
        ht=fk(states(pt),218)['tcp'][:,:3,3]@C[:3,2]
        hit=float(pt[ht.argmin()])
        buttons.append(hit)
        # Path length is from the measured tool centre trajectory sampled at 100 Hz.
        part=np.linspace(cp['t'],prev,int((prev-cp['t'])*100)+1)
        q=fk(states(part),218)['tcp'][:,:3,3]
        travel=np.linalg.norm(np.diff(q,axis=0),axis=1)
        seg.update(part=i,fenBefore=announce['fen'],moves=motion,plan=f(st(announce)),confirm=f(cp['t']),
                   buttonStart=f(p0),button=f(hit),buttonHeight=float(ht.min()-C[:3,2]@C[:3,3]),
                   completed_s=prev-st(announce),active_s=prev-cp['t'],duration_s=(seg['end']-seg['start'])/FPS,
                   path_m=float(travel.sum()),peak=float(travel.max()*(len(part)-1)/(prev-cp['t'])))
        moves.append(seg)
    for item in rests:
        item['pose']=get_pose(B,item['square'],item['points'],item['default'],item['id'])
        if item['square'].startswith('bin') and item['points']:
            stock[item['id']]=np.median(item['points'],axis=0).tolist()
    offBoard=[dict(name=x['id'],default=x['default'],observed=len(x['points']),xy=(np.linalg.inv(B)@x['pose'])[:2,3])for x in rests if x['square'].startswith('bin')]
    diag.update(session=i,start=base,end=base+n,source=m.name,first=first,first_ply=prior+1,last_ply=prior+len(moves),video_zero=z,
        csv_bound_ms=bound,board=B,clock=C,photos=shots_audit,stock=offBoard,origin_utc=z+lo/FPS,end_utc=z+hi/FPS,hold_ends=[],
        source_bounds=[lo,hi],created=shots[0].name,runs=r.name,repeats={k:int((np.diff(v[lo:hi])==0).sum())for k,v in times.items()})
    print('session',i,'frames',n,'moves',len(moves),'transfers',len(active),'held-out mm',diag['held_out_tcp_mm'].round(3),
          'snapshot mismatch',[(s['after'],s['diff'],s['extra_squares'])for s in shots_audit if s['diff']or s['extra_squares']],flush=True)
    assert set(list(board.values())+list(stock.keys()))==set(order)
    return dict(base=base,times=newtime,angles=states,jaw=jaw,active=active,rests=rests,diag=diag,board=board,
                initial_pressed=ss[0]['pressed'],buttons=buttons,moves=moves)

def orient_knights(parts):
    # A close-up estimates the gripper axis modulo pi. Never rotate a knight
    # to accommodate a 180-degree reversal in one of the vision estimates.
    tracks={}
    for name,letter in ids.items():
        if letter.lower()!='n':continue
        nominal=np.pi*(.5 if letter=='N' else -.5)
        acc=0.;samples=[];record=[]
        for part in parts:
            for obj in part['rests']:
                if obj['id']!=name:continue
                record.append((obj,part['diag']['board'],acc))
                if 'approach_yaw'in obj:samples.append(obj['approach_yaw']-acc)
                acc+=obj.get('turn',0)
        base=nominal+.5*np.angle(np.exp(2j*(np.array(samples)-nominal)).sum())
        for obj,B,inc in record:
            obj['pose'][:3,:3]=B[:3,:3]@Rotation.from_euler('z',base+inc).as_matrix()
        tracks[name]=dict(heading_deg=np.rad2deg(base),approaches=len(samples),
             discrepancy_deg=.5*np.rad2deg(np.angle(np.exp(2j*(np.array(samples)-base)))))
    return tracks
def build():
    raw=load(Path('lag.json'))
    delay={r['camera']:float(r['ms'][2])for r in raw if r['session']==0}
    parts=[];start={name:name for name in ids};stock={};base=0
    for i,(a,b) in enumerate(e['ranges']):
        s=assemble(i,base,start,stock,delay)
        parts.append(s)
        start=s['board'];base+=b-a
    moves=sum([s['moves']for s in parts],[])
    assert len(moves)==50 and len(stock)==9
    for s in parts:
        print('stock',s['diag']['session'],[(z['name'],z['observed'])for z in s['diag']['stock']])
    return parts,dict(knights=orient_knights(parts),moves=moves,delay=delay,diagnostics=[s['diag']for s in parts],sessions=e['ranges'],pieces=ids,frames=N,fps=FPS)
if __name__=='__main__' and 'inspect'in sys.argv:
    parts,meta=build()
    write('observations.json',meta)
def reorient(poses,at_land,desired,frac):
    # Close the small residual at release, retain rotation of the gripper throughout.
    rotate=Rotation.from_matrix(desired[:3,:3]@at_land[:3,:3].T).as_rotvec()
    poses[:,:3,:3]=Rotation.from_rotvec(frac[:,None]*rotate).as_matrix()@poses[:,:3,:3]
    poses[:,:3,3]+=frac[:,None]*(desired[:3,3]-at_land[:3,3])
    return float(np.linalg.norm(rotate)*180/np.pi)
def rocker(C,u):
    p=np.array([0.,.024,.03991-.020])
    angles=-.1502*u
    lever=np.tile(np.eye(4),(len(u),1,1))
    lever[:,:3,:3]=Rotation.from_euler('y',angles[:,None]).as_matrix()
    return C@mat(p)@lever@mat(-p)
def make_tape(parts,meta,out):
    out.mkdir(exist_ok=True,parents=True)
    links=list(last(fk(SCENE['q'],218)))
    object_keys=['board','clock','rocker']+['piece_'+name for name in order]
    keys=links+object_keys
    spec=dict(links=links,objects=object_keys,order=order,keys=keys)
    check=[]
    for h,k in enumerate(cams):
        tape=np.lib.format.open_memmap(out/(k+'.npy'),mode='w+',dtype=np.float64,shape=(N,len(keys),4,4))
        timing=np.empty((N,8))
        for s in parts:
            tt=s['times'][h];start=s['base'];a=tape[start:start+len(tt)]
            q=s['angles'](tt);pre=s['jaw'](tt)
            timing[start:start+len(tt)]=np.column_stack([tt,q,pre])
            step=fk(q,pre)
            for j,nm in enumerate(links):a[:,j]=step[nm]
            B=s['diag']['board'];C=s['diag']['clock']
            a[:,keys.index('board')]=B@mat([0,0,-.015])
            a[:,keys.index('clock')]=C
            stroke=0. if s['initial_pressed']=='right' else 1.
            side=np.full(len(tt),stroke)
            for hit in s['buttons']:
                x=np.clip((tt-hit+.12)/.14,0.,1.)
                side+=(1-2*stroke)*x*x*(3.-2*x)
                stroke=1.-stroke
            a[:,keys.index('rocker')]=rocker(C,side)
            assert len(set(x['id']for x in s['rests'][:32]))==32
            for rec in s['rests'][:32]:
                a[:,keys.index('piece_'+rec['id'])]=rec['pose']
            for name,t1,t2,old,dst,ply in s['active']:
                index=keys.index('piece_'+name)
                p,r=np.searchsorted(tt,[t1,t2])
                assert 0<p<r<len(tt)
                srcPose=old['pose'];dest=dst['pose']
                assert np.max(np.abs(a[p,index]-srcPose))<1.e-8
                tcp=fk(s['angles'](np.array([t1,t2])),218)['tcp']
                frame=np.linalg.inv(tcp[0])@srcPose
                attached=step['tcp'][p:r]@frame
                end=tcp[1]@frame
                rel=(tt[p:r]-t1)/(t2-t1)
                frac=rel**2*(3-2*rel)
                turn=reorient(attached,end,dest,frac)
                floor=-.0301 if dst['square'].startswith('bin')else .0
                height=(attached[:,:3,3]-B[:3,3])@B[:3,2]
                attached[:,:3,3]+=np.maximum(0.,floor+.00005-height)[:,None]*B[:3,2]
                a[p:r,index]=attached
                a[r:,index]=dest
                if not h:
                    local=np.linalg.inv(B)@attached
                    height=local[:,2,3]*1e3
                    check.append(dict(ply=ply,symbol=ids[name],id=name,start=p+start,end=r+start,raw_end_mm=np.linalg.norm(end[:3,3]-dest[:3,3])*1e3,
                                  adjust_deg=turn,src=old['square'],dst=dst['square'],tip_delta_mm=(np.linalg.inv(tcp[0])@srcPose)[:3,3]*1e3,
                                  min_height_mm=height.min(),max_height_mm=height.max(),measured=len(dst['points'])))
        assert np.isfinite(tape).all() and np.allclose(tape[:,:,3,:],[0.,0.,0.,1.])
        tape.flush();del tape
        np.save(out/(k+'-timing.npy'),timing)
    write(out/'layout.json',spec)
    write(out/'flight.json',check)
    print('landing correction mm and deg',stat([v['raw_end_mm']for v in check]).round(3),stat([v['adjust_deg']for v in check]).round(3))
    for v in check:
        if v['raw_end_mm']>8 or v['adjust_deg']>18 or not v['measured']:
            print(v['ply'],v['src'],v['dst'],round(v['raw_end_mm'],1),round(v['adjust_deg'],2),v['measured'])
    for s in parts:
        audit=s['diag']
        audit['stock_count']=len(audit['stock'])
    write(out/'trace.json',meta)
    print('path',len(check),'transfers',len(keys),'transforms per exposure',N*4,'exposures')
if __name__=='__main__'and 'inspect'not in sys.argv:
    parts,meta=build()
    make_tape(parts,meta,Path(sys.argv[1]) if len(sys.argv)>1 else Path('path'))

