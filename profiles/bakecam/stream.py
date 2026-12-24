from hybrid import Hybrid
from matte import *
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
class Stream:
    """Own EGL on its worker. Pose i goes into both renderers before either output is used."""
    def __init__(self,cfg,specs,responses,mode='hybrid'):
        self.pool=ThreadPoolExecutor(1)
        full_wrist=mode in ('hybrid3d','photo')
        self.mode='hybrid' if mode=='hybrid3d' else mode
        self.mix=ct.CDLL(str(ROOT/'mix.so')).merge
        self.mix.argtypes=[ct.c_void_p]*3+[ct.c_int];self.mix.restype=None
        self.h=self.pool.submit(Hybrid,cfg,specs,responses,(self.mode,),True,full_wrist).result()
        self.pending=None
    def begin(self,links,cams,objects):
        self.pending=self.pool.submit(self.h.draw,links,cams,objects,None,(self.mode,))
    def finish(self,f):
        layers=self.pending.result()[0][self.mode]
        self.pending=None
        out={}
        for k,img in layers.items():
            a=np.ascontiguousarray(f[k]);d=out[k]=np.empty_like(a)
            assert a.shape==img.shape[:2]+(3,) and a.dtype==np.uint8
            self.mix(a.ctypes.data,img.ctypes.data,d.ctypes.data,img.size//4)
        return out
    def close(self):
        self.pool.submit(self.h.close).result()
        self.pool.shutdown()

    def supported(self,cams):
        for k in self.h.active:
            if k in ('left','right') and np.max(np.abs(cams[k]-np.asarray(self.h.views[k]['T'])))>2e-6:return False
            if k=='shoulder_down':
                t=cams[k];r=np.degrees(np.arctan2(-t[0,2],-t[1,2]))
                if not self.h.angles[0]<=r<=self.h.angles[-1]:return False
                delta=np.deg2rad(self.h.angles[0]-r)
                c,s=np.cos(delta),np.sin(delta)
                rot=np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
                if np.max(np.abs(t-rot@self.h.ta[0]))>2.e-6:return False
        return True
