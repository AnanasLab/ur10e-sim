"""Inspect the recorded streams and derive native sensor geometry without opening any device."""
import sys,json,hashlib,subprocess,platform,csv,statistics
from pathlib import Path
from sorbonne.paths import ROOT,ART
from importlib.metadata import version
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cmd(*args):return subprocess.check_output(args,text=True).strip()
def sensor_info(movie):
    entries=[json.loads(line)for line in (movie.parent/'moves.jsonl').read_text().splitlines() if line.strip()]
    camera=next(x for x in entries if x['event']=='camera' and x['name']==movie.stem)
    with movie.with_suffix('.csv').open()as f:times=list(csv.DictReader(f))
    assert len(times)>1
    encoded=sum(int(x['count'])for x in times)
    rate=(len(times)-1)/(float(times[-1]['monotonic_s'])-float(times[0]['monotonic_s']))
    step=statistics.median(float(y['monotonic_s'])-float(x['monotonic_s'])for x,y in zip(times,times[1:]))
    return dict(capture_profile=camera['profile'],rotated_180=camera.get('rotated_180'),serial=camera.get('serial'),
                arrivals=len(times),written_frames=encoded,duplicate_writes=encoded-len(times),
                observed_mean_hz=rate,interval_median_ms=step*1000)
data=dict(software=dict(system=platform.platform(),python=platform.python_version(),mujoco=version('mujoco'),
     numpy=version('numpy'),scipy=version('scipy'),gcc=cmd('g++','-dumpfullversion'),video=cmd('ffprobe','-version').splitlines()[0]),
     cpu=next(s.split(':')[-1].strip()for s in Path('/proc/cpuinfo').read_text().splitlines()if s.startswith('model name')),
     gpu=cmd('nvidia-smi','--query-gpu=name,driver_version,memory.total,power.limit','--format=csv'),
     reference_hash={},streams={})
for f in ('artifacts/rig.json','artifacts/camera-model.json','sorbonne/physx.py','sorbonne/env.py','sorbonne/mj.py','sorbonne/render.py',
          'sorbonne/gl.py','sorbonne/optics.cpp','tests/benchmark.py','results/motion/003656/sequence.json',
          'results/bench/isaac/off/trajectory.npy','results/bench/mujoco/off/trajectory.npy','results/devices/freshgpu/off/trajectory.npy',
          'source/mac/Documents/Codex/2026-12-10/new-chat/work/live/cams.json','results/contact-held.json',
          'results/contact-isaac-left.json','results/contact-isaac-right.json'):
    data['reference_hash'][f]=sha(ROOT/f)
for scene in ('003656','001548','212636'):
    ref=ROOT/'results/cases'/scene/'case.json'
    c=read(ref)
    data['reference_hash'][str(ref.relative_to(ROOT))]=sha(ref)
    data['streams'][scene]=rows={}
    for k in ('left','right','wrist','shoulder_down'):
        raw=Path(c['images'][k])
        info=json.loads(cmd('ffprobe','-v','error','-select_streams','v:0','-show_entries',
                      'stream=width,height,r_frame_rate,codec_name,pix_fmt,nb_frames','-of','json',str(raw)))['streams'][0]
        rows[k]=dict(file='/'.join(raw.parts[-2:]),**info,**sensor_info(raw))
        assert [info['width'],info['height']]==read(ART/'rig.json')['cameras'][k]['size']
        assert info['r_frame_rate']=='15/1'
config=Path('/home/robot/chess-play/releases/active-1212/live/cameras.json')
if config.is_file():
    live=read(config)
    data['live']=dict(snapshot=str(config),sha256=sha(config),profiles={})
    for k,item in live.items():
        data['live']['profiles'][k]=dict(size=item['size'],model=item['device']['model'],stream=item['device']['stream'])
        if k not in ('left','right'):continue
        assert item['device']['model']=='D455' and item['size']==[1280,800]
        assert item['K']==read(ROOT/'source/mac/Documents/Codex/2026-12-10/new-chat/work/live/cams.json')[k]['K']
    data['live']['recordings']={}
    for name in ['20261212-200815-game6-1407064','20261212-201620-game6-1415036','20261212-202436-game6-1426487','20261212-204054-game6-1477907']:
        folder=Path('/home/robot/chess-recordings')/name
        if not (folder/'moves.jsonl').is_file():continue
        rows={}
        for k in ('left','right'):
            movie=folder/(live[k]['device']['stream']+'.mp4')
            row=sensor_info(movie)
            video=json.loads(cmd('ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate','-of','json',str(movie)))['streams'][0]
            assert row['serial']==live[k]['device']['serial']and row['rotated_180']
            assert row['capture_profile']==[1280,800,15]and (video['width'],video['height'],video['r_frame_rate'])==(1280,800,'15/1')
            rows[k]=dict(file=movie.name,**video,**row)
        data['live']['recordings'][name]=rows
(out/'record.json').write_text(json.dumps(data,indent=2))
print(data['software'])
print('Verified',len(data['streams']),'recordings and',sum(len(r)for r in data['streams'].values()),'streams.')

