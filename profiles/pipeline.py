"""Assemble the measured project from immutable trials without modifying any submitted sources."""
from pathlib import Path
import shutil, os, sys, json, hashlib, subprocess, time, datetime
import numpy as np
root=Path(__file__).resolve().parent
cache=root.parent
main=cache.parent
assert root.name=='atlas-1' and cache.name=='cache' and main.name=='sorbonne-sim'
def ver(n):return cache/('v'+str(n))
r=root/'results';art=root/'artifacts'
def src(n,p):return ver(n)/'results'/p
def cp(p,q,overlay=False):
    if not p.exists() or p.is_symlink():raise RuntimeError('No real source '+str(p))
    if q.is_symlink():raise RuntimeError('Unexpected destination '+str(q))
    if q.exists() and not overlay:raise FileExistsError(str(q))
    q.parent.mkdir(parents=True,exist_ok=True)
    if p.is_dir():
        q.mkdir(exist_ok=True)
        subprocess.run(['cp','-a','--reflink=auto',str(p)+'/.',str(q)+'/'],check=True)
    else:shutil.copy2(p,q)
def take(n,*paths):
    for p in paths:cp(src(n,p),r/p,True)
def ready(n,job):
    path=ver(n)/'logs'/(job+'.exit')
    assert path.is_file()and int(path.read_text().strip())==0,path
def base():
    for job in ['physical9','standalone9','gloss9','high9','calibrate9','guide9','long9','gpu9']:ready(9,job)
    for p in sorted((ver(9)/'results').iterdir()):
        if not p.is_symlink() and (p.is_file() or p.name in ['masks','devices','penetration','cases','endurance','side-phase','dial','zone','cap-test','planes']):
            cp(p,r/p.name,True)
    take(9,'report/contacts.html','fit/surfaces/edgewall')
    take(10,'checkpoints')
    take(11,'lifecycle','compose','speed/ray-budget')
    take(12,'speed/kit-threads','speed/jitter')
    take(13,'fit/optical-variants','fit/mj-visibility')
    take(14,'speed/sustained')
    take(15,'fit/surfaces/support','fit/surfaces/finish')
    take(16,'fit/chromatic')
    # Preserve the train/holdout declaration, camera alignment and full-scene controls.
    for p in ['split.txt','registration-check.json','registration.json','scan.json','scan_frames.json','recovered_views.json','mirror-rays.json']:
        cp(main/'results'/p,r/p,True)
    for e in ['mujoco','isaac']:
        for part in ('bench','bench-960','paired','sensors'):
            take(9,part+'/'+e+'/off')
    print('Independent records imported',flush=True)
def config():
    from sorbonne.model import CUDA_MODES,RASTER_MODES,NATIVE_MODES,RAY_MODES,CYCLES_MODES
    versions={m:9 for m in (*RASTER_MODES,*NATIVE_MODES,*RAY_MODES,*CYCLES_MODES)}
    for m in ['rtx-low','rtx-single','rtx','rtx-still','rtx-room']:versions[m]=14
    for m in ('mj','mj-low'):versions[m]=15
    for m in RASTER_MODES:versions[m]=16
    file=root/'selected.json'
    if file.exists():versions.update(json.loads(file.read_text()))
    return versions
def mode_record(mode,version,allow=False):
    from sorbonne.model import NATIVE_MODES
    engines=['mujoco']if mode in NATIVE_MODES else ['mujoco','isaac']
    data=[]
    for e in engines:
        for part,last in [('bench','metrics.json'),('paired','verified.json'),('sensors','check.json'),('bench-960','metrics.json')]:
            if part=='bench-960'and mode not in ('studio','fast','mj','rtx-live','rtx-speed'):continue
            p=Path(part)/e/mode
            data.append((p,last))
    f=root/'cache'/('ready-'+mode+'.json')
    if f.exists():
        v=json.loads(f.read_text())['version']
        if v!=version:raise RuntimeError('Archive prior result before replacing '+mode)
        return True
    for p,last in data:
        if not (src(version,p)/last).exists():
            if allow:print('pending',version,mode,p);return False
            raise FileNotFoundError(str(src(version,p)/last))
        if (src(version,p)/'failed.json').exists():raise RuntimeError(str(src(version,p)/'failed.json'))
    for p,last in data:take(version,p)
    for side in ['on','off']:
        key=mode+'-'+side
        for group in ('response','optics'):
            q=Path('artifacts')/group/(key+'.json')
            cp(ver(version)/q,root/q,True)
        take(version,'fit/set7/'+key,'fit/optics/'+key)
    row={'mode':mode,'version':version,'dirs':[str(path)for path,last in data]}
    f.write_text(json.dumps(row,indent=2))
    print('OK',mode,version)
    return True
def assets():
    if not (art/'visual.pkl').exists():cp(ver(14)/'artifacts',art,True)
    keep=root/'cache'/'superseded'
    keep.mkdir(parents=True,exist_ok=True)
    for a in list(art.iterdir()):
        if a.name in ('chess.usdc','chess.xml','visual.xml','msh','__pycache__') or a.name.startswith('deck-'):
            if not (keep/a.name).exists():a.replace(keep/a.name)
    versions=config()
    cp(ver(versions['mj'])/'artifacts/light-mj.json',art/'light-mj.json',True)
    cp(ver(versions['mj'])/'artifacts/surround',art/'surround',True)
    for label,mode in [('raster','fast'),('studio','studio')]:
        cp(ver(versions[mode])/('artifacts/light-'+label+'.json'),art/('light-'+label+'.json'),True)
    assert versions['fast']==versions['draft']==versions['soft']
    assert versions['mj']==versions['mj-low']
    for p in ('visual.pkl','extrinsics.json','heads.npy','stand.json','table.json','robot.json','rig.json','pieces.json','scene.json'):
        assert all(hashlib.sha256((ver(n)/'artifacts'/p).read_bytes()).digest()==hashlib.sha256((art/p).read_bytes()).digest() for n in set(versions.values())),p
    print('Checked common physical model and meshes',flush=True)
def collect(strict=True):
    done={k:mode_record(k,v,not strict)for k,v in config().items()}
    print(sum(done.values()),'of',len(done))
    if strict:assert all(done.values())and len(done)==20
def native():
    ready(15,'export15')
    cp(ver(15)/'scenes',root/'scenes',True)
    take(15,'exports')
    print('Scenes included')
def gloss():
    ready(14,'gloss14')
    take(14,'folded/real','folded/frames.json','folded/verified.json')
    for m,v in config().items():
        if v==9:v=14
        assert len(list(src(v,'folded/'+m).glob('*.png')))==246,(m,v)
        take(v,'folded/'+m)
    print('All folded')
def extras():
    ready(15,'mixed1')
    ready(16,'physicalRGB')
    take(15,'lifecycle','fit/chromatic')
    ready(16,'long16')
    take(16,'fit/surfaces/raster-finish','endurance/mujoco/studio','endurance/isaac/studio')
    assert any(path.read_text().strip()=='0'for path in (ver(17)/'logs').glob('phases*.exit'))
    ready(17,'rates1')
    take(17,'speed/phase-rates','phase-grid','report/phase-grid.csv','report/phase-rates.csv')
def lenses():
    for m,v in config().items():
        if v not in (15,16):continue
        assert src(v,'fit/optics/'+m+'-on/.complete').exists(),m
        for group in ('response','optics'):
            for state in ('on','off'):
                q=Path('artifacts')/group/(m+'-'+state+'.json')
                cp(ver(v)/q,root/q,True)
def summary():
    sets={}
    for m,v in sorted(config().items()):
        path=root/'cache'/('ready-'+m+'.json')
        row=json.loads(path.read_text())
        paths=[str(Path('results')/p/'metrics.json')for p in row['dirs']if p.startswith('bench/')]
        paths+=['artifacts/'+d+'/'+m+'-'+side+'.json'for d in ['response','optics']for side in ('on','off')]
        sets[m]=dict(origin=str(ver(v)),sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest()for p in paths})
    (r/'report/sources.json').write_text(json.dumps(sets,indent=2))
if __name__=='__main__':
    for action in sys.argv[1:]:
        {'base':base,'assets':assets,'partial':lambda:collect(False),'complete':collect,'native':native,
         'gloss':gloss,'summary':summary,'lenses':lenses,'extras':extras}[action]()

