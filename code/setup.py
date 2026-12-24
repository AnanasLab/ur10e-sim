"""Create an independent Sorbonne visual profile from the released UR10e."""
import os,shutil
from pathlib import Path
src,dst,root=(Path(os.environ[k]) for k in ('P','D','R'))
assert src!=dst and not (dst/'RELEASED').exists() and (root/'current').resolve()==Path(os.environ['B'])
def link(a,b):
    if b.is_symlink():assert a.resolve()==b.resolve()
    else:b.symlink_to(a.resolve())
for d in ('source/Isaac','artifacts','results','cache','logs','vendor','proof','scenes','code'):
    (dst/d).mkdir(parents=True,exist_ok=True)
for d in ['sorbonne','tools','bin','tests','examples']:
    shutil.copytree(src/d,dst/d,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for d in ('configs','.venv','cache/gllib','cache/blender-4.5.3-linux-x64','results/references','results/cases','results/motion','vendor/ur10e'):
    if (src/d).exists():link(src/d,dst/d)
for top,skip in [('source',('Isaac',)),('source/Isaac',('PhysicalChess.usdc',)),('artifacts',('visual.pkl','msh','robot.json','native'))]:
    for p in (src/top).iterdir():
        if p.name.startswith('deck-') and top=='artifacts':continue
        if p.name not in skip and p.name!='__pycache__':link(p,dst/top/p.name)
shutil.copyfile(src/'artifacts/robot.json',dst/'artifacts/robot.json')
shutil.copyfile(src/'wide.json',dst/'wide.json')
shutil.copytree(root/'cache/rig1290',dst/'vendor/realsense',dirs_exist_ok=True)
shutil.copytree(Path(__file__).parent,dst/'code',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
def sub(p,a,b):
    f=dst/'sorbonne'/p
    t=f.read_text()
    assert t.count(a)==1,(p,a)
    f.write_text(t.replace(a,b))
for p in ('gl.py','native.py'):
    sub(p,'startswith("NVIDIA_")','startswith(("NVIDIA_", "Rig1290_"))')
p=dst/'sorbonne/cycles.py'
t=p.read_text()
a=t.index('            if cfg.robot:',t.index('self.call("caps"'))
b=t.index('                self.call(\n                    "details"',a)
p.write_text(t[:a]+'''            from .visual import records

            meshes = list(records(cfg, {}))
            for r in meshes:
                if r["material"].startswith(("NVIDIA_", "Rig1290_")):
                    self.call("arm", r["owner"], r["material"], r["diffuse"],
                              r["rough"], r["metal"], r["data"].tobytes())
            if cfg.robot:
'''+t[b:].replace('for r in records(cfg, {})','for r in meshes'))
sub('cycles_worker.py','        self.fixed.append((o,k,Matrix.Identity(4)))','        if k:\n            self.fixed.append((o,k,Matrix.Identity(4)))')
sub('cycles_worker.py','        self.templates = {}','''        for o in bpy.data.objects:
            if o.name.startswith("Rounded corner "):
                o.hide_render = True
            if o.name.startswith(("C1_fixed_near_", "C2_fixed_far_")) and not any(
                n in o.name for n in ("_mast", "_boom", "_led_strip", "_mount_top_plate")
            ):
                o.hide_render = True
        self.templates = {}''')
print('Prepared',dst)
