"""Compare both 40-second runs against identical input frames and decode the delivered MP4s."""
from index6 import *
import subprocess as sp
b=Batch('opening')
old=Batch(Path(os.environ['R'])/'results/game6-20261212/render-1')
assert b.n==600 and b.offset==0
x=b.all('metrics')
y=old.all('metrics')[:,:b.n]
checks=b.all('checks');ref=old.all('checks')[:,:b.n]
assert np.array_equal(checks[:,:,1],ref[:,:,1])
r={'full':dict(new=aggregate(x),old=aggregate(y)),'seconds':b.report['seconds'],'cold':b.report['cold'],'n':b.n,'views':{}}
for i,k in enumerate(cams):
    path=b.movie(k)
    inputs=sp.check_output(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=width,height,duration,nb_frames','-of','json',str(path)])
    decoded=sum(1 for frame in read_images(path,0,b.n))
    assert decoded==600
    r['views'][k]=dict(new=aggregate(x[i]),old=aggregate(y[i]),file=path.name,movie=json.loads(inputs)['streams'][0],frames=decoded,changed=int((checks[i,:,0]!=ref[i,:,0]).sum()))
    assert r['views'][k]['changed']>0 or k=='wrist'
print('Before / after',[(g,round(r['full']['old'][g]['mae'],3),round(r['full']['new'][g]['mae'],3)) for g in ('all','robot','work')],flush=True)
Path('../proof/first40.json').write_text(json.dumps(r,indent=2)+'\n')
