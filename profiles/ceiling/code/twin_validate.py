"""RGB comparison from one shared RTX foreground. Sources are decoded only for scoring."""
import os,subprocess,json
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import numpy as np, cv2 as cv
import replay as rp
from scene6 import Reference
from sorbonne import bake_project as bp
from sorbonne.bake_stream import Stream
from sorbonne.room_tone import CameraColor
from sorbonne.render import Renderer
from sorbonne.paths import ROOT,read,write
cv.setNumThreads(1)
T=ROOT; H=T.parent; B=H/'room-next/clear'; Z=Path(os.environ['Z'])
old=read(B/'all_stats.json')
audit=old['audit']
regions=read(T/'code/regions.json')
held=np.linspace(480,12750,20).round().astype(int).tolist()
assert not set(held)&set(audit['train']+audit['test'])
assert not set(audit['test'])&set(audit['train'])
assert (T/'data/tone.json').read_bytes()==(B/'data/tone.json').read_bytes()
def score(k,i,m,y,a,b,live=None):
    masks={'frame':None,'stand':np.uint8(m>0),'bg':np.uint8(m==0)}
    for name,poly in regions.get(k,{}).items():
        if name.endswith(('_panel','_equipment')):
            masks[name]=cv.fillPoly(np.zeros_like(m),[np.int32(poly)],1)*masks['bg']
    errors=dict(previous=cv.absdiff(y,a),twin=cv.absdiff(y,b))
    if live is not None:errors['old_splats']=cv.absdiff(y,live)
    result=dict(k=k,i=i,parts={})
    for name,mask in masks.items():
        n=cv.countNonZero(mask) if mask is not None else m.size
        if not n:continue
        result['parts'][name]=dict(n=n,**{method:float(np.mean(cv.mean(d,mask=mask)[:3])) for method,d in errors.items()})
    return result
def total(rows):
    out={}
    for k in (*rp.keys,'all'):
        subset=[x for x in rows if k=='all' or x['k']==k]
        out[k]={}
        for key in sorted(set().union(*(x['parts'].keys() for x in subset))):
            vals=[x['parts'][key] for x in subset if key in x['parts']]
            weights=[x['n']for x in vals]
            out[k][key]=dict(n=sum(weights),**{u:round(float(np.average([x[u]for x in vals],weights=weights)),4) for u in vals[0] if u!='n'})
    return out
def save(k,b):assert cv.imwrite(str(T/'review'/(k+'.webp')),b[:,:,::-1],[64,101])
def tour(r,mesh):
    q=read(H/'room360/poses.json')
    o=rp.pose(24122)[2]
    grid=[];motion=[]
    enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1280x720','-framerate','15','-i','pipe:0','-pix_fmt','yuv420p','-c:v','libx264','-threads','3','-preset','fast','-crf','16','-movflags','+faststart',str(T/'review/tour.mp4')],stdin=subprocess.PIPE)
    try:
        for i,base in enumerate(q):
            for j,u in enumerate(np.linspace(-1,1,31)):
                a=np.deg2rad(np.array(base)+np.sin(u*np.pi/2)*np.array([12,0,0,4,6,0]))
                l=rp.last(rp.fk(a,102));c=rp.cameras(l)
                for _ in range(6 if j==0 else 1):_,images,_=r.capture(l,c,o)
                b=images['wrist']
                enc.stdin.write(b.tobytes())
                if j==15:grid.append(cv.resize(b,(464,261),interpolation=cv.INTER_AREA))
                def layer(s):
                    s.begin(l,c,o)
                    raw=s.pending.result()['wrist'];s.pending=None
                    return raw
                h=layer(r.stream);m=layer(mesh)
                mask=r.stream.pool.submit(r.stream.h.mask.get,'wrist').result()
                delta=cv.absdiff(m[:,:,:3],h[:,:,:3]).max(2)
                inner=(cv.dilate(mask,np.ones((9,9),'u1'))==0)
                motion.append(dict(pose=i,step=j,visible=int(inner.sum()),uncovered=int(((h[:,:,3]==255)&inner).sum()),changed=int((delta>2).sum())))
        grid.append(np.zeros_like(grid[-1]))
        cv.imwrite(str(T/'review/tour.jpg'),np.concatenate([np.hstack(grid[i:i+2]) for i in range(0,6,2)])[:,:,::-1],[1,92])
    finally:
        enc.stdin.close()
        assert enc.wait()==0
    return motion
def main():
    cfg=rp.cfg;r=Renderer(SimpleNamespace(cfg=cfg,quality=cfg.quality,led=False))
    prior=None;mesh=None
    refs={k:Reference(k) for k in rp.keys}
    try:
        r.reset(rp.specs)
        assert sum('Ceiling_fit_' in x[0] and x[4]>0 for x in r.device.kit.call('gfx_emitter_list'))==9
        bp.ROOT=B
        prior=Stream(replace(cfg,background='mesh'),rp.specs,r.responses)
        CameraColor(prior,B)
        bp.ROOT=T
        finish=r.stream.finish
        report={'sha256':read(T/'data/manifest.json')['sha256'],'train':audit['train']}
        tests=[('historical',audit['test']),('additional',held)]
        if os.environ.get('TOUR_ONLY')=='1':
            assert read(T/'reports/validation.json')['sha256']==report['sha256']
            report=read(T/'reports/validation.json')
            assert len(report['additional']['ids'])==20
            tests=[]
        for name,ids in tests:
            rows=[];mismatches=0
            for idx,i in enumerate(ids):
                for k in rp.keys:
                    pos=rp.pose(i,k)
                    for _ in range(8 if idx==0 else 2):r.capture(*pos)
                    prior.h.active=(k,);prior.begin(*pos)
                    def pair(raw):
                        nonlocal a
                        a=prior.finish(raw)[k]
                        return finish(raw)
                    a=None;r.stream.finish=pair
                    _,images,_=r.capture(*pos)
                    r.stream.finish=finish
                    b=images[k]
                    m=r.stream.pool.submit(r.stream.h.mask.get,k).result()
                    assert (a[m>0]==b[m>0]).all()
                    if name=='historical':
                        fn=str(Z/'runs/check'/f'{k}-{i}-')
                        y=np.load(fn+'ref.npy')
                        live=np.load(fn+'live.npy')
                        mismatches+=int(np.count_nonzero((m>0)!=(np.load(fn+'mask.npy')>0)))
                    else:y=refs[k].read(i);live=None
                    assert b.shape==a.shape==y.shape and b.std()>6
                    rows.append(score(k,i,m,y,a,b,live))
                    if i==24122:
                        save(k,b);save(k+'-before',a)
                        if k!='left':save(k+'-ref',y)
                        else:
                            redacted=np.full_like(y,[21,29,31]);redacted[m>0]=y[m>0]
                            save(k+'-ref',redacted)
                if idx%20==0:print(name,idx,len(rows),flush=True)
            report[name]=dict(ids=ids,stats=total(rows),mask_mismatches=mismatches if name=='historical' else None)
            print(name,report[name]['stats']['all'],'diff',mismatches,flush=True)
            write(T/'reports'/(name+'.json'),rows);write(T/'reports/validation.json',report)
        prior.close();prior=None
        mesh=Stream(replace(cfg,background='mesh'),rp.specs,r.responses)
        mesh.h.active=('wrist',)
        motion=tour(r,mesh)
        report['motion']=dict(n=len(motion),visible=sum(x['visible']for x in motion),uncovered=sum(x['uncovered']for x in motion),max_delta_px=max(x['changed']for x in motion),changed_frames=sum(x['changed']>0 for x in motion))
        write(T/'reports/motion.json',motion)
        write(T/'reports/validation.json',report)
        print('motion',report['motion'],flush=True)
    finally:
        bp.ROOT=T
        for ref in refs.values():ref.close()
        if prior:prior.close()
        if mesh:mesh.close()
        r.close()
if __name__=='__main__':main()

