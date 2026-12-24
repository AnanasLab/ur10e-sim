from pathlib import Path
import os,shutil
D,R,Z=map(lambda k:Path(os.environ[k]),('D','R','Z'))
assert D.resolve()==(R/'current').resolve() and D!=Z
Z.mkdir(exist_ok=True)
for path in ('source','artifacts','configs','cache','results','wide.json','.venv'):
    if not (Z/path).exists():(Z/path).symlink_to(D/path)
for path in ['data','logs','proof','runs','reports']:(Z/path).mkdir(exist_ok=True)
for path in ('sorbonne','tools','bin'):
    shutil.copytree(D/path,Z/path,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
if not (Z/'code').exists():(Z/'code').symlink_to(R/'bakecam')
print(Z)
