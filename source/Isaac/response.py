"""Per-camera RGB curve shared by all material and rendering variants."""
import ctypes as ct
import json
from pathlib import Path
import numpy as np
def region_for(path):
    if '/RecordedSet/' in path:
        return 1 if '/Chessboard' in path else 2
    return 2 if path.startswith('/World/UR10e/') else 0

class CameraResponse:
    def __init__(self,name):
        here=Path(__file__).parent
        curve=json.loads((here/'curves.json').read_text())[name]
        self.lut=np.array(curve,dtype=np.uint8,order='C')
        assert self.lut.shape==(256,3)
        self.xy=np.empty(0,np.float32)
        model=json.loads((here/'camera-model.json').read_text())[name]
        if any(model['D']):
            w,h=model['size'];K=np.asarray(model['K'])
            k1,k2,p1,p2,k3=model['D']
            y,x=np.indices((h,w),np.float32)
            dx=(x-K[0,2])/K[0,0];dy=(y-K[1,2])/K[1,1]
            x,y=dx,dy
            for _ in range(6):
                rr=x*x+y*y
                radial=1+rr*(k1+rr*(k2+rr*k3))
                x,y=((dx-2*p1*x*y-p2*(rr+2*x*x))/radial,
                     (dy-p1*(rr+2*y*y)-2*p2*x*y)/radial)
            self.xy=np.stack((np.clip(x*K[0,0]+K[0,2],0,w-1),np.clip(y*K[1,1]+K[1,2],0,h-1)),axis=2).astype('f4')
        self.apply=ct.CDLL(str(here/'rgb.so')).response
        self.apply.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
        self.apply.restype=None
    def __call__(self,pixels,seg):
        src=np.ascontiguousarray(pixels)
        h,w,n=src.shape;assert src.dtype==np.uint8 and n in (3,4)
        dst=np.empty((h,w,3),dtype=np.uint8)
        self.apply(src.ctypes.data,dst.ctypes.data,self.lut.ctypes.data,h,w,n,self.xy.ctypes.data if self.xy.size else None)
        return dst
