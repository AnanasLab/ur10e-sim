"""Stage an immutable, audited install on the same volume, then publish by rename."""
from pathlib import Path
import os,sys,subprocess as sp,json,shutil,hashlib,argparse
from source6 import sha,load,write,cams,N,FPS,F,src,runs,names
from audit6 import verify
from serve_match import ALLOWED
from index6 import Batch
root=Path.home()/'sorbonne-sim'
source=Path.cwd()
assert source==root/'cache/match6-20261212' and N==25870 and FPS==15
release=root/'results/game6-20261212'
default=['archive.py','campaign.py','contours.py','index6.py','lag.py','opening.py','pairs.py','path6.py',
         'pixels.cpp','pixels.py','proof.py','report6.py','scene6.py','source6.py','serve_match.py',
         'player.html','player.css','player.js','monitor6.py','grid6.py','stability6.py','audit6.py','publish.py','replay.sh','README.md']
def place(src,dst,link=False):
    assert src.is_file() and src.stat().st_size>0 and not src.is_symlink(),src
    dst.parent.mkdir(parents=True,exist_ok=True)
    assert not dst.exists(),dst
    if link:os.link(src,dst)
    else:shutil.copy2(src,dst)
def manifest(stage):
    # Hard links are used only for large completed files in the same archive.
    results={};memo={}
    for pp in sorted(stage.rglob('*')):
        if pp.is_dir()or pp.name in ('sha256.txt',)or '__pycache__'in pp.parts:continue
        assert pp.is_file()and not pp.is_symlink(),pp
        stat=pp.stat();k=(stat.st_dev,stat.st_ino)
        if k not in memo:memo[k]=sha(pp)
        results[str(pp.relative_to(stage))]=memo[k]
    return results
def make(args):
    assert not release.exists(),f'Already installed at {release}. Use --verify.'
    for f in default:assert (source/'code'/f).is_file(),f
    if args.audited:
        check=load(Path('audit.json'))
        assert check['frames']==N and check['proxy']==args.proxy
    else:
        check=verify(source,args.proxy)
        write('audit.json',check)
    stage=release.parent/('.'+release.name+'.stage-'+str(os.getpid()))
    stage.mkdir()
    code=stage/'code';web=stage/'web';media=web/'game6'
    media.mkdir(parents=True)
    for f in default:place(source/'code'/f,code/f)
    place(code/'README.md',stage/'README.md')
    sp.run(['g++','-O3','-march=native','-shared','-std=c++17','-fPIC',str(code/'pixels.cpp'),'-o',str(code/'metric_kernel.so')],check=True)
    for x in ['lag.json','audit.json','stability.json']:place(source/x,stage/x)
    for x in ['survey/record.json','survey/frames.json']:place(source/x,stage/x)
    for x in ['layout.json','trace.json','flight.json',*[f'{k}{s}.npy'for k in cams for s in ('','-timing')]]:
        place(source/'path'/x,stage/'path'/x,link=x.endswith('.npy'))
    for x in ['areas.csv','data.json','time.csv','numbers.js','moves.csv','frames.csv.gz','areas.json']:
        place(source/'stats'/x,stage/'stats'/x)
        if x!='areas.json':place(stage/'stats'/x,media/x,True)
    for x in ['quality/check.json',*[str(x.relative_to(source))for x in (source/'quality').glob('*.npz')]]:
        place(source/x,stage/x,x.endswith('.npz'))
    place(stage/'quality/check.json',media/'check.json')
    (media/'quality.js').write_bytes(b'window.GAMECHECK='+(media/'check.json').read_bytes()+b';\n')
    for k in cams:
        place(source/'proof'/(k+'.json'),stage/'proof'/(k+'.json'))
    for folder in ['render-1','pure-1','pure-2','pure-3']:
        obj=Batch(folder)
        for f in ['load.csv','report.json','params.json']:place(source/folder/f,stage/folder/f)
        for k in cams:
            for r in obj.rows[k]:
                for ext in (['.npz','.zst']if folder=='render-1'else ['.npz']):
                    f=r['tag']+ext
                    place(source/folder/f,stage/folder/f,True)
            if folder=='render-1':
                f=k+'.mp4'
                place(source/obj.movie(k),stage/folder/f,True)
                place(stage/folder/f,media/('render-'+f),True)
    for k in [*cams,'all','grid']:
        s=args.proxy if k=='all'else k
        place(source/'twins'/(s+'.mp4'),media/(k+'.mp4'),True)
        place(source/'twins'/(s+'.json'),stage/'pairs'/(k+'.json'))
    assert sha(media/'grid.mp4')==load(stage/'pairs/grid.json')['sha256']
    for x in ['opening.mp4','opening.jpg']:place(source/x,media/x)
    for f in ('player.js','player.css'):place(code/f,media/f)
    site=(code/'player.html').read_text()
    assert site.count('<html lang="ru">')==1
    (web/'Game6.html').write_text(site.replace('<html lang="ru">','<html lang="ru" data-stream>'))
    write(web/'status.json',dict(title='Game 6',frames=N,hz=FPS,profile='Studio',cameras=cams,
        native_files=['render-'+k+'.mp4'for k in cams],compact=check['files']['all']['sha256']))
    assert {str(q.relative_to(web)) for q in web.rglob('*')if q.is_file()}==ALLOWED
    # These source paths are documented but never served over HTTP.
    origin=[F/'edit.json']
    for x in src:
        origin.append(x/'moves.jsonl')
        origin.extend(x/(k+'.csv')for k in names.values())
        origin.extend(x/(k+'.mp4')for k in names.values())
    for run in runs:
        origin.extend(sorted(run.glob('[0-9]*.json')))
        origin.append(run/'events.jsonl')
    records=[]
    for p in origin:
        stat=p.stat()
        records.append(dict(file=str(p),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=sha(p)))
    write(stage/'inputs.json',records)
    m=manifest(stage)
    for k,v in check['files'].items():
        assert m['web/game6/'+k+'.mp4']==v['sha256']
    (stage/'sha256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in m.items()))
    print('Verified',len(m),'release files and',len(records),'source files',flush=True)
    assert not release.exists()
    stage.rename(release)
    print('PUBLISHED',release,flush=True)
def installed():
    q=load(release/'web/status.json')
    assert q['frames']==N
    m=manifest(release)
    assert m=={s.split('  ',1)[1]:s.split('  ',1)[0]for s in (release/'sha256.txt').read_text().splitlines()}
    for srcfile in load(release/'inputs.json'):
        assert sha(Path(srcfile['file']))==srcfile['sha256'],srcfile['file']
    print('VERIFIED',release,len(m),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--proxy',choices=['all','all256','all384','lite'],default='all')
    a.add_argument('--audited',action='store_true')
    a.add_argument('--verify',action='store_true')
    args=a.parse_args()
    if args.verify:installed()
    else:make(args)
