"""Assemble the HD player from already encoded files without further losses."""
from pathlib import Path
import json,shutil,os,sys,hashlib
from index6 import Batch,cams,np
p=Path.cwd()
atlas=Path(os.environ['R'])/'results/game6-20261212'
web=p.parent/'web'
root=web/'game6'
root.mkdir(parents=True,exist_ok=True)
proof=p.parent/'proof'
def build():
    d=json.loads((p/'stats/data.json').read_bytes())
    control=json.loads((atlas/'stats/data.json').read_bytes())
    assert d['n']==control['n']==25870 and d['steps'][0]['start']==0
    assert [(s['start'],s['end'],s['san'])for s in d['steps']]==[(s['start'],s['end'],s['san'])for s in control['steps']]
    assert d['summary']==control['summary']
    r=Batch('render-1');a=Batch(atlas/'render-1')
    identical={}
    for k in cams:
        real=r.read(k,'checks')[:,1]
        assert np.array_equal(real,a.read(k,'checks')[:,1])
        identical[k]=int(np.sum(a.read(k,'checks')[:,0]==r.read(k,'checks')[:,0]))
        for tag,f in [('',r.movie(k)),('atlas-',a.movie(k)),('real-',atlas/'web/game6'/(k+'.mp4'))]:
            dst=root/(tag+k+'.mp4')
            if not dst.exists():os.link(f,dst)
            assert dst.samefile(f)
    for f in ['numbers.js','time.csv','moves.csv','areas.csv']:shutil.copyfile(p/'stats'/f,root/f)
    (root/'atlas.json').write_text(json.dumps(control['overall']))
    (web/'status.json').write_text(json.dumps(dict(title='Game 6',frames=25870,version='UR10e 6.2')))
    check=p/'quality/check.json'
    if check.exists():
        quality=json.loads(check.read_text())
        for k in cams:
            assert quality['native'][k]['decoded']==25870
        shutil.copyfile(check,root/'check.json')
    else:(root/'check.json').write_text('{}')
    shutil.copyfile(p.parent/"code/ur.js",root/"ur.js")
    shutil.copyfile(p.parent/'code/Game6.html',web/'Game6.html')
    report=dict(count=d['n'],capture_hashes_verified=4*d['n'],same_rgb_frames=identical,old=control['overall'],new=d['overall'],render=d['render'],old_render=control['render']['production'])
    (proof/'game6.json').write_text(json.dumps(report,indent=2))
    print('Time',d['render']['production']['cold'],d['render']['times_realtime'])
    print('Compared',[(g,round(report['old']['total'][g]['mae'],4),round(report['new']['total'][g]['mae'],4))for g in ['all','work','background','robot']])
if __name__=='__main__':build()
