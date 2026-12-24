"""Build a separate full-resolution profile for the two D455s. No sensor is opened."""
import json
import hashlib
from pathlib import Path
import shutil
import sys
import argparse

import numpy as np
from sorbonne.paths import ROOT, ART

def read(path):
    return json.loads(path.read_bytes())

def save(path,x):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(path)

def off_references(full):
    blender=Path('cache/blender-4.5.3-linux-x64')
    if (ROOT/blender).is_dir()and not (full/blender).exists():(full/blender).symlink_to(ROOT/blender)
    links=full/'results/references'
    if (ROOT/'results/references').is_dir()and not links.exists():links.symlink_to(ROOT/'results/references')
    for engine in ('mujoco','isaac'):
        sub=Path('results/bench')/engine/'off'
        (full/sub).parent.mkdir(parents=True,exist_ok=True)
        if not (full/sub).exists():(full/sub).symlink_to(ROOT/sub)
        assert (full/sub).resolve()==(ROOT/sub).resolve()

def create(full):
    full=full.resolve()
    marker=full/'wide.json'
    if full.exists():
        if marker.is_file()and read(marker)['base']==str(ROOT):
            off_references(full)
            return
        raise FileExistsError(f'Choose a new folder for the 1280 by 800 profile: {full}')
    source=ROOT/'source/mac/Documents/Codex/2026-12-10/new-chat/work/live/cams.json'
    a=read(source)
    model=read(ART/'camera-model.json')
    rig=read(ART/'rig.json')
    details=dict(base=str(ROOT),source=str(source.relative_to(ROOT)),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 conversion='u_small = .6*(u_full - 639.5) + 319.5, v_small = .6*(v_full - 399.5) + 239.5',
                 rgb_set_bytes=3*(1920*1080+1280*720+2*1280*800),camera={})
    for k in ('left','right'):
        # The installed side cameras have a 180 degree roll compared with the
        # sensor calibration. Keep the corrected extrinsics from the release.
        src=a[k]
        assert src['size']==[1280,800]
        assert model[k]['size']==[640,480]
        K=np.array(src['K'],float)
        K[:2,2]=[1279,799]-K[:2,2]
        D=np.array(src['D'],float)
        D[2:4]*=-1
        rec=K.copy()
        rec[:2,:2]*=.6
        rec[:2,2]=[319.5,239.5]+.6*(K[:2,2]-[639.5,399.5])
        diff=np.max(abs(rec-model[k]['K']))
        assert diff<1e-8 and np.max(abs(D-model[k]['D']))<1e-12
        val=dict(K=K.tolist(),D=D.tolist(),size=[1280,800])
        assert all(rig['cameras'][k][v]==model[k][v]for v in val)
        rig['cameras'][k].update(val)
        model[k].update(val)
        details['camera'][k]=dict(**val,backprojection_max_px=float(diff))
    full.mkdir(parents=True)
    for name in ('logs','results','cache','artifacts/optics'):
        (full/name).mkdir(parents=True)
    for name in ('sorbonne','tests','tools'):
        shutil.copytree(ROOT/name,full/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('source','configs','results/cases','results/motion','results/devices','cache/gllib'):
        (full/name).symlink_to(ROOT/name)
    custom=full/'artifacts'
    for f in ART.iterdir():
        if f.name not in ('optics','camera-model.json','rig.json'):
            (custom/f.name).symlink_to(f)
    save(custom/'camera-model.json',model)
    save(custom/'rig.json',rig)
    for f in (ART/'optics').glob('*.json'):
        data=read(f)
        for k in ('left','right'):
            if not data.get(k):continue
            v=data[k]
            assert v['shape']==[480,640],(f,v['shape'])
            v['shape']=[800,1280]
            p=v['parameters']
            # Maintain the same radial falloff per ray, not per pixel.
            p[9]=(p[9]-319.5)/.6+639.5
            p[10]=(p[10]-239.5)/.6+399.5
            p[11]*=.6**2
        save(custom/'optics'/f.name,data)
    off_references(full)
    save(marker,details)
    print('Prepared wide profile',full,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    create(parser.parse_args().folder)

