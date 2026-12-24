"""Assemble, verify and install measured data without touching archival inputs or external datasets."""
from pathlib import Path
import csv, datetime, hashlib, json, os, shutil, subprocess, sys
from pipeline import root,cache,main,ver,r,cp
new=cache/'install-atlas-1'
old=cache/'before-atlas-1'
published=cache/'promoted-atlas-1.json'
index=new/'.staged'
store=new/'results'
attachments=('README.md','bin','configs','docs','examples','job','launchers','requirements.txt','sorbonne','tests','tools','source-map.json')
separate={'report','handoff','fit'}
shared={'references','motion','gaussian'}
def done(name):
    path=root/'logs'/(name+'.exit')
    assert path.is_file()and int(path.read_text().strip())==0,path
def prepare(d):
    assert not old.exists() and not published.exists()
    d.mkdir(parents=True,exist_ok=True)
def mark(data,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False))
def readycopy(p,t):
    flag=index/(str(t.relative_to(new)).replace('/','_')+'.json')
    if flag.is_file():
        assert t.exists()
        return
    print('Stage',t.relative_to(new),flush=True)
    cp(p,t,True)
    mark({'source':str(p)},flag)
def filehash(f):
    with open(f,'rb')as buffer:return hashlib.file_digest(buffer,'sha256').hexdigest()
def check_source():
    declared=json.loads((root/'source-map.json').read_text())
    seen={}
    wrong=[]
    for src,entry in declared.items():
        p=(root/entry['dest']).resolve()
        if p not in seen:seen[p]=(p.stat().st_size,filehash(p))
        if seen[p]!=(entry['bytes'],entry['sha']):wrong.append([src,str(p)])
    print(len(declared),'source paths',len(seen),'distinct files',len(wrong),'mismatches',flush=True)
    mark(dict(declared=len(declared),files=len(seen),mismatch=wrong,logical_bytes=sum(s for s,d in seen.values())),root/'results/report/source-check.json')
    assert not wrong,wrong[:5]
def copydata():
    done('proofs')
    prepare(new)
    check_source()
    assert {p.name for p in r.iterdir()if p.is_symlink()}==shared
    for p in sorted(r.iterdir()):
        if p.name not in separate|shared:readycopy(p,store/p.name)
    for name in ['scenes','artifacts']:readycopy(root/name,new/name)
    readycopy(root/'viewer/public/im',new/'viewer/public/im')
    for p in ('plate-cook','penetration','speed'):
        if p=='plate-cook':readycopy(ver(4)/'results'/p,store/p)
        else:
            for d in (ver(4)/'results'/p).iterdir():
                if d.is_dir()and not (store/p/d.name).exists():readycopy(d,store/p/d.name)
    readycopy(ver(6)/'results/dial-metrics',store/'dial-metrics')
    readycopy(ver(7)/'results/riglab',store/'riglab')
    fit=store/'fit'
    readycopy(main/'results/fit',fit)
    for v,names in [(2,['anchors','ceiling','mj-deck','mj-uv','plates.jpg','residual','rtx-room','set4','wall-rtx']),
                     (3,['chosen.json','estimate.json','set5','set6']),
                     (8,['surfaces'])]:
        for n in names:readycopy(ver(v)/'results/fit'/n,fit/n)
    readycopy(ver(2)/'results/fit/studio',fit/'studio-v2')
    readycopy(ver(3)/'results/fit/optics',fit/'optics-v3')
    for p in sorted((r/'fit').iterdir()):
        if p.name=='surfaces':
            for tree in p.iterdir():readycopy(tree,fit/'surfaces'/tree.name)
        else:readycopy(p,fit/p.name)
    for v in range(2,18):readycopy(ver(v)/'logs',new/'logs/releases'/ver(v).name)
    check_trees()
    mark({'prepared':datetime.datetime.now().isoformat()},new/'.data')
def check_trees():
    for path in (store,new/'scenes',new/'artifacts',new/'viewer/public'):
        links=subprocess.check_output(['find',str(path),'-type','l','-print','-quit'],text=True).strip()
        assert not links,(path,links)
    for mode,c in json.loads((r/'report/sources.json').read_text()).items():
        for rel,digest in c['sha256'].items():assert filehash(new/rel)==digest,rel
    for p,count in [('quality/per-frame.csv',9140),('quality/cross.csv',4800),('quality/summary.csv',347)]:
        with (store/p).open()as f:assert len(list(csv.DictReader(f)))==count,p
    print('Verified data layout',flush=True)
def textcode():
    prepare(new)
    assert (new/'.data').exists()
    for k in attachments:cp(root/k,new/k,True)
    for p in (root/'viewer').iterdir():
        if p.name!='public':cp(p,new/'viewer'/p.name,True)
    for p in (root/'viewer/public').iterdir():
        if p.name!='im':cp(p,new/'viewer/public'/p.name,True)
    done('retest1')
    done('allImages')
    done('lastCopy')
    cp(r/'handoff',store/'handoff',True)
    cp(r/'speed/endpoints',store/'speed/endpoints',True)
    cp(r/'report',store/'report',True)
    cp(root/'logs',new/'logs/releases/atlas-1',True)
    # Copy no bytecode from a staging path.
    for name in ('sorbonne','tests','tools','examples','artifacts'):
        for p in list((new/name).rglob('__pycache__')):
            if p.is_dir() and not p.is_symlink():
                dest=cache/'stage-bytecode'/p.relative_to(new)
                if dest.exists():dest=dest.with_name(dest.name+str(datetime.datetime.now().timestamp()))
                dest.parent.mkdir(parents=True,exist_ok=True)
                p.rename(dest)
    for p in (root/'sorbonne').glob('*.py'):
        assert filehash(p)==filehash(new/'sorbonne'/p.name)
    mark({'prepared':datetime.datetime.now().isoformat()},new/'.text')
def publish():
    for fname in ['.data','.text']:assert (new/fname).is_file()
    assert not old.exists()and not published.exists()
    check_trees()
    dirs=[Path('results')/q.name for q in sorted(store.iterdir())]+[Path(p)for p in ['scenes','artifacts',*attachments,'viewer','logs/releases']]
    assert len(set(dirs))==len(dirs)and not any(p.name in shared for p in dirs)
    for k in dirs:
        assert (new/k).exists() and not (new/k).is_symlink() and not (main/k).is_symlink(),k
        assert (main/k).parent.resolve().is_relative_to(main)
    old.mkdir()
    original={str(k):(main/k).exists()for k in dirs}
    mark(original,old/'layout.json')
    changed=[]
    try:
        for k in dirs:
            dst=main/k
            src=new/k
            b=old/k
            changed.append(k)
            if dst.exists():
                b.parent.mkdir(parents=True,exist_ok=True)
                dst.rename(b)
            src.rename(dst)
        assert all((main/k).exists()for k in dirs)
        assert all((main/'results'/k).is_dir()for k in shared)
        assert all((main/k).is_dir()for k in ('review','source','cache','.venv'))
        stamp=dict(at=datetime.datetime.now().isoformat(),main=str(main),backup=str(old),installed=[str(k) for k in dirs])
        mark(stamp,published)
    except BaseException:
        for k in reversed(changed):
            if (main/k).exists() and not (new/k).exists():(main/k).rename(new/k)
            if (old/k).exists():(old/k).rename(main/k)
        raise
    print('Promoted',len(dirs),'paths to',main,'backup',old)
for action in sys.argv[1:]:
    dict(data=copydata,code=textcode,publish=publish,verify=check_trees,inputs=check_source)[action]()

