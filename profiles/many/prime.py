"""Opt-in Isaac profile. Pay for one generation-1 GC during Kit setup, before the first episode."""
from pathlib import Path
import argparse,hashlib,shutil
from sorbonne.paths import ROOT
from wide_profile import save,read

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def create(dest):
    dest=dest.resolve()
    marker=dest/'initial-collection.json'
    worker=Path('sorbonne/worker.py')
    original=ROOT/worker
    assert (ROOT/'wide.json').is_file(), 'Use a profile built by wide_profile.py'
    if dest.exists():
        if marker.is_file():
            spec=read(marker)
            assert spec['source']==str(ROOT) and spec['worker_in']==sha(original)
            assert spec['worker_out']==sha(dest/worker)
            return
        raise FileExistsError('Choose an unused directory for the optional profile')
    # Modify only the private copy, retaining the actual physics source and GC thresholds.
    text=original.read_text()
    anchor='                physics = Physics(cfg) if not want_render else None\n'
    assert text.count(anchor)==1
    change=anchor+('                if not want_render:\n'
                   '                    import gc\n'
                   '                    gc.collect(1)\n')
    updated=text.replace(anchor,change)
    compile(updated,str(dest/worker),'exec')
    dest.mkdir(parents=True)
    for folder in ('cache','logs','results'):
        (dest/folder).mkdir()
    shutil.copytree(ROOT/'sorbonne',dest/'sorbonne',ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
    for item in ['artifacts','configs','source','tools','tests','results/cases','results/motion','results/bench',
                 'results/devices','results/references','cache/gllib','cache/blender-4.5.3-linux-x64']:
        if (ROOT/item).exists():(dest/item).symlink_to(ROOT/item)
    shutil.copyfile(ROOT/'wide.json',dest/'wide.json')
    target=dest/worker
    assert target.resolve()==target and target.read_text()==text
    target.write_text(updated)
    assert (dest/'sorbonne/physx.py').read_bytes()==(ROOT/'sorbonne/physx.py').read_bytes()
    marker_data=dict(source=str(ROOT),worker_in=sha(original),worker_out=sha(target),physics=sha(ROOT/'sorbonne/physx.py'),
                     generation=1,once=True,gc_enabled=True)
    save(marker,marker_data)
    print('Prepared optional early collection path',dest,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    create(p.parse_args().folder)

