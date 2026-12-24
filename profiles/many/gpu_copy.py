"""Isolated test build for the alternate PhysX GPU solver with the same Env API."""
import sys, shutil, hashlib, json
from pathlib import Path
from sorbonne.paths import ROOT
dest=Path(sys.argv[1]).resolve()
assert dest!=ROOT
dest.mkdir(exist_ok=True,parents=True)
for path in ('logs','results','cache'):
    (dest/path).mkdir(exist_ok=True)
for folder in ('sorbonne','tests','tools'):
    shutil.copytree(ROOT/folder,dest/folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
for relative in ('artifacts','configs','source','results/cases','results/motion','results/bench','results/devices','cache/gllib'):
    src=ROOT/relative
    link=dest/relative
    if not link.is_symlink():link.symlink_to(src)
    assert link.resolve()==src.resolve()
if (ROOT/'wide.json').is_file():shutil.copy2(ROOT/'wide.json',dest/'wide.json')
p=dest/'sorbonne/physx.py'
s=p.read_text()
assert s.count('CreateEnableGPUDynamicsAttr(False)')==1
s=s.replace('CreateEnableGPUDynamicsAttr(False)','CreateEnableGPUDynamicsAttr(True)')
for q in ('"',"'"):
    s=s.replace(f'CreateBroadphaseTypeAttr({q}SAP{q})',f'CreateBroadphaseTypeAttr({q}GPU{q})')
assert s.count('CreateBroadphaseTypeAttr("GPU")')+s.count("CreateBroadphaseTypeAttr('GPU')")==1
p.write_text(s)
print('Prepared',dest,hashlib.sha256(p.read_bytes()).hexdigest())

