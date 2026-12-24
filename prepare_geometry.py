# Rebuild the collision data only using Sorbonne's own build.py.
from pathlib import Path
import runpy,sys,types
root=Path.cwd()
sys.path.insert(0,str(root/'tools'))
pkg=types.ModuleType('sorbonne')
pkg.__path__=[str(root/'sorbonne')]
sys.modules['sorbonne']=pkg
t=Path('tools/build.py').read_text().split('u = Usd.Stage.Open')[0].replace('from pxr import Usd, UsdGeom, UsdShade','')
exec(t)
scene = read(ATLAS / "work/four/scene.json")
rig = read(USD / "cameras.json")
for k, c in rig['cameras'].items():
 c["T_reference"] = scene["cams"][k][0]
 c["K"], c["D"], c["size"] = scene["cams"][k][1:]
write(ART / "rig.json",rig)
write(ART / "scene.json",scene)
write(ART / "table.json",dict(Q=Q.tolist(),center=center.tolist(),X=geo["X"]/1000,Y=geo["Y"]/1000,H=geo["H"]/1000))
print('Arm',len(arm["attachments"]),[g['name'] for g in arm['attachments']])
