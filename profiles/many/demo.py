#!/usr/bin/env python3
"""Read one actual four-camera observation from the installed standard or 1280x800 side profile.

Example on the benchmark server:
    .venv/bin/python results/parallel-20261212/code/demo.py --engine mujoco --full
"""
import argparse, sys, os, subprocess
from pathlib import Path
import numpy as np

def main():
    source=Path(__file__).resolve().parent
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root',type=Path,default=Path.cwd())
    a.add_argument('--profile-dir',type=Path)
    a.add_argument('--engine',choices=['isaac','mujoco'],default='mujoco')
    a.add_argument('--quality',choices=['mj','rtx-speed','studio','cycles'],default='studio')
    a.add_argument('--full',action='store_true',help='Use 1280 by 800 on both D455s')
    a.add_argument('--save',type=Path,help='Optional new directory for the four lossless PNGs')
    a.add_argument('--native',action='store_true',help='Also save unprocessed renderer RGB in a native/ subdirectory of --save')
    a.add_argument('--prime-kit',action='store_true',help='Use an optional isolated --full Isaac profile that collects generation 1 once at setup')
    a.add_argument('--compare',type=Path,help='Compare full Studio side RGB to step 8 in a published sides/ folder')
    opts=a.parse_args()
    if opts.native and opts.save is None:a.error('--native needs a new --save directory')
    if opts.prime_kit and not (opts.full and opts.engine=='isaac'):a.error('--prime-kit applies only to --engine isaac --full')
    if opts.compare is not None:
        if not (opts.full and opts.engine=='mujoco'and opts.quality=='studio'):
            a.error('--compare uses --full --engine mujoco --quality studio')
        opts.compare=opts.compare.resolve()
    base=opts.root.resolve()
    if not (base/'sorbonne/env.py').exists():raise SystemExit('Pass the installed Sorbonne directory with --root.')
    if opts.save is not None:opts.save=opts.save.resolve()
    folder=base
    if opts.full:
        folder=(opts.profile_dir or base/'results/parallel-20261212/full').resolve()
        subprocess.run([sys.executable,source/'wide_profile.py',folder],
                       env=dict(os.environ,PYTHONPATH=str(base)),cwd=base,check=True)
    if opts.prime_kit:
        prepared=folder.with_name(folder.name+'-primed')
        subprocess.run([sys.executable,source/'prime.py',prepared],env=dict(os.environ,PYTHONPATH=str(folder)),cwd=folder,check=True)
        folder=prepared
    sys.path.insert(0,str(folder))
    os.environ.update(PYTHONPATH=str(folder),MUJOCO_GL='egl')
    os.chdir(folder)
    import cv2
    cv2.setNumThreads(1)
    from sorbonne import Config,Env
    from sorbonne.paths import ROOT
    from tests.benchmark import target
    assert ROOT==folder
    start,actions=target()
    env=Env(Config(engine=opts.engine,quality=opts.quality,chess=True,led=True,seed=1209))
    try:
        env.reset(options=start)
        for _ in range(4):env.step()
        for act in actions[:8]:obs,_,_,_,info=env.step(act)
        assert obs['tick']==192
        expected={'wrist':(1280,720),'shoulder_down':(1920,1080),
                  'left':(1280,800)if opts.full else (640,480),'right':(1280,800)if opts.full else(640,480)}
        assert set(obs['rgb'])==set(expected)
        if opts.save is not None:opts.save.mkdir(parents=True,exist_ok=False)
        if opts.native:
            native=env.render(raw='native')
            assert env.tick==obs['tick']and set(native)==set(expected)
            (opts.save/'native').mkdir()
            for k,raw in native.items():
                assert raw.shape==obs['rgb'][k].shape and raw.dtype==np.uint8
                assert cv2.imwrite(str(opts.save/'native'/(k+'.png')),cv2.cvtColor(raw,cv2.COLOR_RGB2BGR))
        for k,rgb in obs['rgb'].items():
            w,h=expected[k]
            assert rgb.shape==(h,w,3) and rgb.dtype==np.uint8 and not rgb.flags.writeable
            assert obs['frames'][k]['tick']==obs['tick']and rgb[::15,::15].std()>8
            if opts.save is not None:
                assert cv2.imwrite(str(opts.save/(k+'.png')),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            if opts.compare is not None and k in ('left','right'):
                ref=cv2.imread(str(opts.compare/f'{k}-wide.png'))
                assert ref is not None and ref.shape==rgb.shape
                delta=np.abs(rgb.astype('i2')-ref[:,:,::-1])
                fraction=np.count_nonzero(delta)/delta.size
                print('Full-frame check',k,'MAE',float(delta.mean()),'max',int(delta.max()),'changed fraction',fraction)
                assert delta.max()<=3 and fraction<.001
            print(k,w,h,'RGB uint8',rgb.nbytes,flush=True)
        print('tick',obs['tick'],'total bytes',sum(x.nbytes for x in obs['rgb'].values()),'contacts',len(info['contacts']))
    finally:
        env.close()

if __name__=='__main__':main()

