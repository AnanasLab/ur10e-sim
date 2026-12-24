from layout import *
from pathlib import Path
import hashlib
out={}
for name in ['room1','room2']:
 folder=W/'runs'/name
 d=[json.loads(line)for line in (folder/'positions.jsonl').read_text().splitlines()]
 q=np.rad2deg(np.stack([z['q']for z in d]))
 info=dict(images=len(list(folder.glob('*.png'))),time_s=d[-1]['time']-d[0]['time'],start_deg=q[0].tolist(),end_deg=q[-1].tolist(),max_return_error_deg=float(np.max(abs(q[-1]-q[0]))),q1_peak_deg_s=float(np.rad2deg(np.max(np.abs([x['v'][0] for x in d])))),q1_command_deg_s=float(np.degrees(.05)),stopped=bool(not d[-1]['running'] and max(np.abs(d[-1]['v']))<.001),settled_angles=[r['angle']for r in d if r['event']=='settled'])
 assert info['max_return_error_deg']<.01 and info['stopped']
 out[name]=info
r=json.load(open(W/'reports/quality.json'))
base=json.load(open(W.parent/'project-d415/reports/quality.json'))
assert [(e['mode'],e['i'],e['n'],e['b']) for e in r['detail']]==[(e['mode'],e['i'],e['n'],e['b'])for e in base['detail']]
out['evaluated_frames']=len(r['detail'])
out['game_camera_frames']=sum('project'in e for e in r['detail'])
out['max_change_inside_mask']=r['leak']
out['rgb_mae_background']={k:dict(previous=base['stats'][k]['project'][1],new=v['project'][1])for k,v in r['stats'].items()}
out['transfer_definition']='fraction of bright source pixels in the hand-selected scan polygon with more than 50% weight from D415. Before mesh visibility and video encoding.'
out['mapped']={k+': '+t['area']:round(t['transferred']/t['n'],4)for k,a in json.load(open(W/'reports/transfer.json'))['layers'].items()for t in a}
print(out['rgb_mae_background'],out['mapped'])
assert out['max_change_inside_mask']==0 and out['game_camera_frames']==400
(W/'reports/check.json').write_text(json.dumps(out,indent=2))
