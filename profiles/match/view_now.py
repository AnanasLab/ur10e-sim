from pathlib import Path
import os,json,shutil
from serve_match import ALLOWED
src=Path.cwd()
p=src/'viewer'
p.mkdir(exist_ok=True)
code=p/'code';web=p/'web';media=web/'game6'
media.mkdir(parents=True,exist_ok=True)
code.mkdir(exist_ok=True)
for f in ['serve_match.py']:shutil.copyfile(src/'code'/f,code/f)
for x in ['player.js','player.css']:shutil.copyfile(src/'code'/x,media/x)
(web/'Game6.html').write_text((src/'code/player.html').read_text().replace('<html lang="ru">','<html lang="ru" data-stream>'))
(web/'status.json').write_text(json.dumps(dict(title='Game 6',frames=25870,hz=15)))
for f in ['numbers.js','data.json','moves.csv','time.csv','areas.csv','frames.csv.gz']:shutil.copyfile(src/'stats'/f,media/f)
shutil.copyfile(src/'quality/check.json',media/'check.json')
(media/'quality.js').write_bytes(b'window.GAMECHECK='+(media/'check.json').read_bytes()+b';\n')
for x in ['opening.mp4','opening.jpg']:shutil.copyfile(src/x,media/x)
for fname in ['wrist','shoulder_down','left','right','all']:
    for pref,folder in [('', 'twins'),('render-','render-1')]:
        if pref and fname=='all':continue
        f=media/(pref+fname+'.mp4')
        if not f.exists():os.link(src/folder/(fname+'.mp4'),f)
assert all((web/n).is_file()for n in ALLOWED)
print('GAME6 ready',len(ALLOWED))
