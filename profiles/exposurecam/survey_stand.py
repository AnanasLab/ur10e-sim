"""One supervised pan, no change of gripper or other joints. Default is dry run."""
from contextlib import ExitStack
from clearance import check_sweep,robot,pose,fk
from basketball_policy.model import vec
from still import *
import numpy as np,fcntl,json,signal
os.environ['OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT']='3'
def ensure(value,msg):
    if not value: raise RuntimeError(msg)
def watch():
    ensure(not (root/'STOP').exists() and not (Path.home()/'basketball/STOP').exists(),'stop requested')
def controls(cap,orig):
    exp,ae=cv.CAP_PROP_EXPOSURE,cv.CAP_PROP_AUTO_EXPOSURE
    cap.set(exp,orig[1]);cap.set(ae,orig[0])
    print('camera restored',cap.get(ae),cap.get(exp),flush=True)
    ensure(cap.get(ae)==orig[0] and (orig[0]==3 or cap.get(exp)==orig[1]),'failed to restore controls')
def grab(cap,count):
    for _ in range(count):
        ok,a=cap.read()
        if not ok or a is None:raise RuntimeError('RGB timed out')
    return a
def open_cam(i,stack):
    name=video_path(i)
    p=subprocess.run(['fuser',name],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    ensure(p.returncode==1 and not p.stdout,'busy camera')
    for trial in range(3):
        v=cv.VideoCapture(name,cv.CAP_V4L2)
        try:
            ensure(v.isOpened(),'camera unavailable')
            before=(v.get(cv.CAP_PROP_AUTO_EXPOSURE),v.get(cv.CAP_PROP_EXPOSURE))
            ensure(before[0]in (3,1) and before[1]>0,'bad controls')
            for k,val in [(3,1920),(4,1080),(5,6 if i==4 else 15),(cv.CAP_PROP_BUFFERSIZE,2)]:v.set(k,val)
            a=grab(v,12)
            ensure(a.shape==(1080,1920,3) and a.std()>8,'check RGB')
        except RuntimeError as err:
            v.release()
            if trial==2:raise
            print('reopening',i,err,flush=True)
            time.sleep(.5);continue
        stack.callback(v.release);stack.callback(controls,v,before)
        ensure(v.set(cv.CAP_PROP_AUTO_EXPOSURE,1) and v.get(cv.CAP_PROP_AUTO_EXPOSURE)==1,'manual exposure')
        return v
def shoot(streams,path,angle):
    pics=[]
    for e in [82,166,285]:
        for v in streams.values():ensure(v.set(cv.CAP_PROP_EXPOSURE,e),'exposure')
        for i,v in streams.items():
            im=grab(v,6)
            ensure(im.std()>3,'invalid RGB')
            name=path/f'view{angle:02d}-{i}-{e}.png'
            ensure(cv.imwrite(str(name),im,[cv.IMWRITE_PNG_COMPRESSION,1]),'write RGB')
            pics.append(cv.resize(im,(432,243),interpolation=cv.INTER_AREA))
    cv.imwrite(str(root/'proof'/f'{path.name}{angle:02d}.jpg'),np.vstack([np.hstack(pics[j:j+2])for j in range(0,6,2)]))
    print('brackets',angle,flush=True)
def route(q,offset):
    prev=q.copy()
    for a in [5,10,15,20,25,30,25,20,15,10,5,0]:
        target=q.copy()
        target[0]-=np.deg2rad(a)
        qs=np.linspace(prev,target,29)
        tcp=np.stack([vec(fk(s)[0]@pose(offset))for s in qs])
        ensure(np.max(np.linalg.norm(tcp[:,:3]-np.linspace(tcp[0,:3],tcp[-1,:3],len(qs)),axis=1))<.001,'arc too large')
        ensure(abs(prev[0]-target[0])<.088 and np.array_equal(prev[1:],target[1:]),'wrong turn')
        cmd=f'movej({target.tolist()},a=0.11,v=0.05,t=0,r=0)'
        yield a,cmd,dict(q=qs,start=tcp[0],goal=tcp[-1],seconds=3.0)
        prev=target
def main(active):
    with ExitStack()as stack:
        lock=stack.enter_context((Path.home()/'basketball/.policy.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch();robot.ready()
        r=robot.state()
        check_sweep(r)
        q,offset=r['q'],r['offset']
        batch=list(route(q,offset))
        path=root/'runs'/('room1' if active else 'checkrgb')
        path.mkdir(exist_ok=not active)
        f=stack.enter_context((path/'positions.jsonl').open('w',buffering=1))
        def log(event,**kw):
            f.write(json.dumps(dict(event=event,time=time.time(),**kw),default=lambda v:v.tolist())+'\n')
        log('initial',**r)
        cams={i:open_cam(i,stack) for i in [4,3]}
        shoot(cams,path,0)
        robot.verify(robot.state(),q,offset)
        if not active:
            print('dry run',len(batch),'segments, NO motion',flush=True)
            return
        d=robot.Driver(r,watch,log)
        started=time.monotonic();back=False
        for a,body,edge in batch:
            watch();ensure(time.monotonic()-started<120,'overrun')
            d.command(edge['q'][0],body,edge)
            p=robot.state()
            robot.verify(p,edge['q'][-1],offset)
            print('settled',a,round(float(np.degrees(p['q'][0])),3),flush=True)
            log('settled',angle=a,**p)
            if not back and a in (10,20,25,30):
                shoot(cams,path,a)
            if a==30:back=True
        robot.verify(robot.state(),q,offset)
        robot.ready();print('home verified',flush=True)
if __name__=='__main__':main(sys.argv[1:]==['--supervised-pan'])
