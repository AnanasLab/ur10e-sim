"""Passive RGB snapshots. No motion interface."""
import os,sys,time,subprocess
from pathlib import Path
import cv2 as cv
from cameras import video_path
from camera_rig import DEVICES,NATIVE_SIZES
root=Path(os.environ['W'])
def take(i,tag,n=12):
    path=video_path(i)
    p=subprocess.run(['fuser',path],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    assert p.returncode==1 and not p.stdout,(path,'in use')
    size=(1920,1080)if i==4 else NATIVE_SIZES[i]
    cap=cv.VideoCapture(path,cv.CAP_V4L2)
    try:
        assert cap.isOpened()
        for prop,val in [(3,size[0]),(4,size[1]),(5,6 if i==4 else 15),(cv.CAP_PROP_BUFFERSIZE,2)]:cap.set(prop,val)
        for _ in range(n):
            ok,frame=cap.read()
            if not ok:raise RuntimeError(('capture failed',i))
        h,w=frame.shape[:2]
        print(i,tag,w,h,cap.get(5),'AE',cap.get(cv.CAP_PROP_AUTO_EXPOSURE),'exp',cap.get(cv.CAP_PROP_EXPOSURE),flush=True)
        assert frame.std()>6
        assert cv.imwrite(str(root/'data'/f'{tag}-{i}.png'),frame)
        assert cv.imwrite(str(root/'proof'/f'{tag}-{i}.jpg'),cv.resize(frame,(768,round(768*h/w)),interpolation=cv.INTER_AREA))
    finally:cap.release()
if __name__=='__main__':
    for i in sys.argv[2:]:
        try:take(int(i),sys.argv[1])
        except Exception as e:print(e,flush=True)

