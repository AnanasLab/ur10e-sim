"""Assemble the measured campaign, preserving first takes and independent load evidence."""
from pathlib import Path
import argparse, csv, hashlib, json, statistics, shutil
from run import CASES, PUSH

def load(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def getrate(path):return statistics.median(v['throughput']for v in load(path)['rows'])
def copy(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    if src.resolve()==dst.resolve():raise ValueError('Choose an output separate from the source')
    tmp=dst.with_suffix('.tmp')
    shutil.copyfile(src,tmp)
    tmp.replace(dst)

def merge(source,control,out):
    log=control/'selection.json'
    selection=load(log) if log.is_file()else {'policy':{},'attempts':[],'first':{}}
    checked={a['key']:a for a in selection['attempts'] if a['selected']}
    assert len(checked)==sum(bool(a['selected'])for a in selection['attempts'])
    source_exists=source.is_dir()
    assert source_exists and source.resolve()!=out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    changed={}
    for name in CASES:
        for n in CASES[name][3]:
            key=name+'/'+str(n)+'.json'
            orig=source/key
            if key in checked:
                r=checked[key]
                extra=control/'accepted'/key
                assert sha(extra)==r['sha256']
                assert r['load']['qualified']and r['load']['other_cores_max_block']<=selection['policy']['max_other_cores']
                assert 0<=r['load']['other_compute_mib_max']<=selection['policy']['max_other_compute_mib']
                if orig.is_file():
                    assert sha(orig)==r['first_sha256']
                    copy(orig,out/'first'/key)
                else:assert r['first_sha256'] is None
                copy(extra,out/key)
                changed[key]=dict(series=name,envs=n,first_sps=getrate(orig)if orig.exists()else None,
                    selected_sps=getrate(extra),first_sha256=r['first_sha256'],sha256=r['sha256'],**r['load'])
            elif orig.is_file():copy(orig,out/key)
    for name,(_,n)in PUSH.items():
        path=source/name/('push-'+str(n)+'.json')
        if path.is_file():copy(path,out/name/path.name)
    for loc in (source,control/'accepted'):
        for f in loc.glob('profile-*/record.json'):
            if loc==source or not (source/f.parent.name/'record.json').is_file():copy(f,out/f.parent.name/f.name)
    for folder in ['real-full','real-mj','real-rtx-speed','real-cycles','cycles-mujoco','cycles-isaac','lens-studio','lens-mj','lens-rtx-speed','lens-cycles']:
        for f in (source/folder).glob('*'):
            if f.suffix in ('.png','.jpg','.webp','.json')and(folder!='cycles-isaac' or f.suffix=='.json'):
                copy(f,out/folder/f.name)
    for f in list(source.glob('steady-*/*.json'))+list(source.glob('pause-*/record.json'))+list(source.glob('primed-*/record.json')):
        copy(f,out/f.parent.name/f.name)
    for f in source.glob('cadence-*/*.json'):
        copy(f,out/f.parent.name/f.name)
    for f in source.glob('detail-*/record.json'):
        copy(f,out/f.parent.name/'record.json')
    source_light=source.parent/'light'
    for name in ['record.json','map.csv']:
        f=source_light/name
        if f.is_file():copy(f,out/'light'/name)
    for f in source_light.glob('20261212-*.csv'):copy(f,out/'light'/f.name)
    for key in ['rgb-restarts/record.json','setup/record.json','setup/endpoints.csv','receiver-640/record.json','receiver-1280/record.json','receiver-clean-640/record.json','receiver-clean-1280/record.json']:
        if (source/key).is_file():copy(source/key,out/key)
    for name in ['profile-mujoco-studio','profile-mujoco-mj','profile-isaac-rtx-speed']:
        for f in (source/name).glob('*.png'):
            copy(f,out/name/f.name)
    if log.is_file():
        copy(log,out/'selection.json')
        for f in control.glob('*.csv'):
            if any(f.stem==Path(r['file']).parts[0]for r in selection['attempts']):copy(f,out/'load'/f.name)
        for tag in ('load-nativeFquiet.csv','load-D455PackedMJ.csv'):
            f=control.parent/tag
            if f.is_file():copy(f,out/'load'/f.name)
        if changed:
            with (out/'retested.csv').open('w',encoding='utf-8-sig',newline='')as f:
                w=csv.DictWriter(f,fieldnames=list(next(iter(changed.values()))))
                w.writeheader();w.writerows(changed.values())
    print('Controlled repetitions',len(changed))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('control',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    merge(a.source,a.control,a.out)

