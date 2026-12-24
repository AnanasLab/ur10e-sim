"""Independent check of a distributed Sorbonne package from the installation and the measurements."""
from pathlib import Path
import datetime, csv, json, os, sys, re, hashlib, subprocess, zipfile, shutil
import numpy as np
from PIL import Image
from sorbonne.paths import ROOT,ART,RESULT,read,write
from sorbonne.model import RIG,TABLE
from sorbonne import load_state
from tools.delivery import check

def sha(path):
    with open(path,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha_manifest(folder):
    table={}
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        h,k=line.split('  ',1)
        p=folder/k
        assert k not in table and len(h)==64 and p.is_file()and not p.is_symlink() and p.resolve().is_relative_to(folder)
        table[k]=h
        assert sha(p)==h,k
    return table
def verify_media(d):
    rows=[]
    for f in sorted(d.glob('*.png')):
        k=f.stem.removesuffix('-raw')
        with Image.open(f)as pic:
            assert pic.size==tuple(RIG[k]['size'])and pic.mode=='RGB',(f,pic.size,pic.mode)
            pix=np.asarray(pic)
            assert pix.dtype==np.uint8 and np.std(pix)>8,(f,pix.dtype,pix.std())
            rows.append(dict(file=f.name,camera=k,raw=f.stem.endswith('-raw'),width=pic.width,height=pic.height,
                std=round(float(pix.std()),4),mean=round(float(pix.mean()),4),hash=sha(f)))
    return rows

def audit(root,stage='final'):
    assert root.is_relative_to(ROOT/'cache')and root.name=='sorbonne'
    cert=ROOT/'logs'/('validation-'+root.parent.name.removeprefix('copy.'))
    cert.mkdir(exist_ok=True,parents=True)
    stats=dict(runtime=str(root),measured=datetime.datetime.now().astimezone().isoformat(),step=stage)
    manifest=sha_manifest(root)
    stats['package_files']=len(manifest)
    stats['manifest_sha256']=sha(root/'SHA256SUMS')
    assert all((root/name).stat().st_mode & 0o111 for name in ('bin/sorbonne','launchers/Compare.command','report/Compare.command'))
    assert sha(root/'launchers/Compare.command')==sha(root/'report/Compare.command')
    releases=[]
    for name in ('sorbonne-linux-x86_64.tar.zst','sorbonne-code.zip'):
        p=ROOT/'release'/name
        h=sha(p)
        assert p.with_name(name+'.sha256').read_text().strip()==h+'  '+name
        releases.append(dict(file=name,bytes=p.stat().st_size,sha256=h))
    stats['archives']=releases
    with zipfile.ZipFile(ROOT/'release'/'sorbonne-code.zip')as f:
        assert f.testzip()is None
        for name in f.namelist():
            assert name.startswith('sorbonne/')
            key=name[len('sorbonne/'):]
            assert sha(ROOT/key)==manifest[key]==hashlib.sha256(f.read(name)).hexdigest(),key
        stats['code_files']=len(f.namelist())
    for name in manifest:
        if name.startswith(('artifacts/','scenes/','configs/','docs/','sorbonne/','examples/','tools/','tests/')):
            assert sha(ROOT/name)==manifest[name],name
    exported=read(root/'scenes/manifest.json')
    for name,item in exported.items():
        p=root/'scenes'/name
        assert sha(p)==item['sha256']and p.stat().st_size==item['bytes']
    stats['scene_files']=len(exported)
    stats['near_m']={k:v['near']for k,v in RIG.items()}
    for key in ('mujoco','isaac'):
        assert read(RESULT/'exports'/key/'visibility.json')['ok']
    stats['table_rows']=dict(check(root/'report'))
    check(RESULT/'report')
    for name,h in manifest.items():
        if name.startswith('report/'):
            assert sha(RESULT/name)==h,name
    stats['python']=read(root/'results/install.json')
    assert stats['python']['root']==str(root)and not stats['python']['missing_profiles']and stats['python']['drop_tick']==240
    assert (root/'cache/blender-4.5.3-linux-x64/blender').resolve().is_relative_to(root)
    assert '/.local/opt/isaac' in stats['python']['isaac']
    assert read(RESULT/'report/gallery-check.json')['index_sha256']==sha(ROOT/'viewer/public/atlas.json')
    stats['gallery']=read(RESULT/'report/gallery-check.json')
    stats['sources']=read(RESULT/'report/source-check.json')
    assert not stats['sources']['mismatch']
    if stage=='files':
        write(cert/'files.json',stats)
        print('Files verified',len(manifest),stats['code_files'],stats['scene_files'])
        return
    src=root/'results'
    captures=[];standalone=[];clients=[]
    for engine in ('isaac','mujoco'):
        for scene in ('empty','stand','drop','chess','chess_led'):
            d=src/'exports'/engine/scene
            check_native=read(d/'verified.json')
            images=verify_media(d)
            assert len(images)==4 and check_native['steps']==240 and abs(check_native['time']-1)<1e-6
            assert len(check_native['images'])==4
            assert len(check_native['states'])==dict(drop=2,chess=32,chess_led=32).get(scene,0)
            for x in images:
                from_main=RESULT/'exports'/engine/scene/x['file']
                with Image.open(d/x['file'])as a, Image.open(from_main)as b:
                    err=float(np.abs(np.asarray(a).astype('i2')-np.asarray(b)).mean())
                assert err<12.,(d,x['camera'],err)
                x.update(native_mae=err)
            captures.extend([dict(run='native',engine=engine,scene=scene,**q)for q in images])
            standalone.append(dict(engine=engine,scene=scene,tick=check_native['steps'],time_s=check_native['time'],
                 moving_objects=len(check_native['states']),contacts=check_native['contacts'],worst_mae=max(x['native_mae']for x in images)))
        for run,frames in [('demo',[15]),('replay',[0,5,7]),('resumed',[15])]:
            for frame in frames:
                d=src/(run+'-'+engine)/f'{frame:06d}'
                inputs=read(d/'state.json')
                info,observation=inputs['info'],inputs['observation']
                assert info['engine']==engine and info['tick']==observation['tick']==16*frame
                assert info['time_s']==frame/15 and info['frame_id']==frame
                assert 'objects'not in observation and 'contacts'not in observation
                images=verify_media(d)
                assert len(images)==(0 if run=='resumed'else 8)
                for x in images:
                    k=x['camera']
                    stamp=observation['frames'][k]
                    assert stamp['tick']==16*frame and stamp['frame_id']==frame
                    assert np.asarray(info['cameras'][k]['T']).shape==(4,4)
                captures.extend([dict(run=run,engine=engine,frame=frame,**q)for q in images])
                clients.append(dict(engine=engine,scenario=run,profile=info['quality'],frame=frame,tick=info['tick'],
                                count=len(info['objects']),contacts=len(info['contacts']),restore=info.get('restored_by')))
                if run=='demo':
                    assert set(info['objects'])=={'block','ball'} and info['contacts']
                    for obj in info['objects'].values():
                        z=(np.array(obj['pose'])[:3,3]-TABLE['center']) @ np.array(TABLE['Q'])[:,2]
                        assert .019<z<.021,z
                if run=='resumed':
                    assert len(info['objects'])==34
                    act=read(root/'artifacts/replay.json')['actions'][-1]
                    np.testing.assert_array_equal(observation['q'],act['q'])
                    assert info['restored_by']==('replay'if engine=='isaac'else 'mjSTATE_INTEGRATION')
        episode=load_state(src/(engine+'.episode'))
        assert episode['tick']==112 and episode['engine']==engine
    stats.update(native=standalone,clients=clients,checked_png=len(captures))
    assert len(captures)==104
    write(cert/'samples.json',captures)
    if stage=='examples':
        write(cert/'examples.json',stats)
        print('CLI verified',len(captures),len(standalone),len(clients))
        return
    assert (ROOT/'logs/releaseFinal.exit').read_text().strip()=='0'
    assert 'Verified '+str(root)in(ROOT/'logs/releaseFinal.log').read_text()
    stats['handoff']=read(src/'handoff/summary.json')
    assert stats['handoff']['cases']==80 and stats['handoff']['rgb']==608
    assert stats['handoff']['max_pose']==stats['handoff']['max_velocity']==0.
    assert stats['handoff']['worst_mae']<8.0
    stats['tests']={}
    for engine in ('mujoco','isaac'):
        c=read(src/('physics-'+engine+'.json'))
        assert c['steps']==9000 and c['ticks']==144960 and c['worker_gone']and c['recreate']
        stats['tests'][engine]={'steps':c['steps'],'ticks':c['ticks'],'worker_gone':True,'recreate':True}
    stats['demo_snippets']=len(read(src/'examples.json'))
    assert stats['demo_snippets']==5
    write(cert/'certificate.json',stats)
    shutil.copy2(cert/'certificate.json',RESULT/'report/release-check.json')
    shutil.copy2(src/'handoff/handoff.csv',RESULT/'report/release-frames.csv')
    print('Release certified',len(captures),stats['handoff'])

if __name__=='__main__':audit(Path(sys.argv[1]).resolve(),sys.argv[2]if len(sys.argv)>2 else 'final')

