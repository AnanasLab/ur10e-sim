"""Publish the finished profile through the existing symbolic link."""
import json,os,hashlib
from pathlib import Path
src,dst,root=(Path(os.environ[k])for k in ('B','D','R'))
flag=dst/'RELEASED';cur=root/'current'
assert cur.is_symlink() and cur.resolve()==src
v=json.loads((dst/'proof/verified.json').read_text())
assert len(v['scenes'])==5 and len(v['motion'])==3
assert all(max(x.values())<1.e-6 for x in v['motion'].values())
for f,s in v['outputs'].items():assert hashlib.sha256((dst/f).read_bytes()).hexdigest()==s
for f in ['wrist','shoulder_down','right','left']:
    assert (dst/'proof/optix/000001'/(f+'.png')).stat().st_size>10000
assert (root/'logs/d415_cycles.exit').read_text().strip()=='0'
assert not flag.exists()
flag.write_text('UR10e 6.2 · IMG_1290 · D415 upper horizontal and lower calibrated\n')
link=root/('.visual-'+str(os.getpid()))
link.symlink_to(dst.relative_to(root))
assert cur.resolve()==src
os.replace(link,cur)
print('Active:',cur.resolve())
