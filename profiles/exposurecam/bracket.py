"""Acquire stationary RGB brackets. Restore the initial V4L2 exposure controls."""
from still import *
import numpy as np,fcntl
def photos(i,tag,settings):
    path=video_path(i)
    p=subprocess.run(['fuser',path],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    assert p.returncode==1 and not p.stdout,(path,'in use')
    size=(1920,1080)if i==4 else NATIVE_SIZES[i]
    cap=cv.VideoCapture(path,cv.CAP_V4L2)
    assert cap.isOpened()
    ae=cv.CAP_PROP_AUTO_EXPOSURE; exp=cv.CAP_PROP_EXPOSURE
    before=cap.get(ae),cap.get(exp)
    print(i,before,flush=True)
    changed=False
    def frames(n):
        for j in range(n):
            ok,a=cap.read()
            if not ok:raise RuntimeError('No RGB')
        return a
    try:
        assert before[0]in (1,3) and before[1]>0
        for prop,val in [(3,size[0]),(4,size[1]),(5,6 if i==4 else 15),(cv.CAP_PROP_BUFFERSIZE,2)]:cap.set(prop,val)
        frames(6)
        changed=True
        assert cap.set(ae,1) and cap.get(ae)==1
        images=[]
        for e in settings:
            assert cap.set(exp,e)
            a=frames(7)
            print(i,tag,cap.get(exp),a.shape,round(float(a.mean()),1),round(float((a.min(2)>249).mean()),4),flush=True)
            assert cv.imwrite(str(root/'data'/f'{tag}-{i}-{e}.png'),a)
            if i==1:a=cv.rotate(a,cv.ROTATE_180)
            images.append(cv.resize(a,(480,round(480*a.shape[0]/a.shape[1])),interpolation=cv.INTER_AREA))
        assert cv.imwrite(str(root/'proof'/f'{tag}-{i}.jpg'),np.vstack(images))
    finally:
        if changed:
            cap.set(exp,before[1])
            cap.set(ae,before[0])
            print(i,'restored',cap.get(ae),cap.get(exp),flush=True)
            assert cap.get(ae)==before[0]
            if before[0]==1:assert cap.get(exp)==before[1]
        cap.release()
if __name__=='__main__':
    with (Path.home()/'basketball/.policy.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i in sys.argv[2:]:
            for attempt in range(3):
                try:
                    photos(int(i),sys.argv[1],[20,55,110])
                    break
                except RuntimeError as err:
                    print(err,flush=True)
                    if str(err)!='No RGB':raise
                    time.sleep(.7)
