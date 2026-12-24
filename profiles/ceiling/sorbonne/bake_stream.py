from .bake_project import Project
from .bake_matte import *
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
class Stream:
    """Own EGL on its worker. Pose i goes into both renderers before either output is used."""
    def __init__(self,cfg,specs,responses):
        self.pool=ThreadPoolExecutor(1)
        self.mix=ct.CDLL(str(ROOT/'mix.so')).merge
        self.mix.argtypes=[ct.c_void_p]*3+[ct.c_int];self.mix.restype=None
        self.h=self.pool.submit(Project,cfg,specs,responses).result()
        self.pending=None
    def begin(self,links,cams,objects):
        self.pending=self.pool.submit(self.h.draw,links,cams,objects)
    def finish(self,f):
        layers=self.pending.result()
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
