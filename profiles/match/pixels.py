"""Full-frame integer RGB error, lossless geometric masks and native MP4 output."""
from source6 import *
import ctypes as ct, subprocess as sp, os
from fractions import Fraction
def fun(lib,key,ret,*params):
    fx=getattr(ct.CDLL(lib),key)
    fx.argtypes=list(params)
    fx.restype=ret
    return fx
ptr=ct.c_void_p;length=ct.c_size_t
hash64=fun('libxxhash.so.0','XXH3_64bits',ct.c_uint64,ptr,length)
zstd=fun('libzstd.so.1','ZSTD_compress',length,ptr,length,ptr,length,ct.c_int)
unpack=fun('libzstd.so.1','ZSTD_decompress',length,ptr,length,ptr,length)
err=fun(str(Path(__file__).with_name('metric_kernel.so')),'count_rgb',None,ct.c_long,ptr,ptr,ptr,ptr)
def rgb_hash(rgb):
    assert rgb.dtype==np.uint8 and rgb.flags.c_contiguous
    return hash64(rgb.ctypes.data,rgb.nbytes)
def compare(sim,real,label):
    assert sim.shape==real.shape==(*label.shape,3)
    assert real.dtype==sim.dtype==label.dtype==np.uint8
    assert sim.flags.c_contiguous and real.flags.c_contiguous and label.flags.c_contiguous
    stats=np.empty((12,6),'i8')
    err(label.size,sim.ctypes.data,real.ctypes.data,label.ctypes.data,stats.ctypes.data)
    assert int(stats[:,0].sum())==label.size
    return stats
class Masks:
    def __init__(self,p,k,store=True):
        self.pos=0
        w,h=sizes[k];self.buf=np.empty(2*h*w,'u1');self.shape=(h,w)
        self.fp=p.open('wb'if store else 'rb')
    def save(self,img):
        n=zstd(self.buf.ctypes.data,self.buf.nbytes,img.ctypes.data,img.nbytes,1)
        assert 0<n<self.buf.nbytes
        self.fp.write(memoryview(self.buf)[:n])
        span=self.pos,n
        self.pos+=n
        return span
    def read(self,pos,n):
        if self.fp.tell()!=pos:self.fp.seek(int(pos))
        data=self.fp.read(int(n))
        arr=np.empty(self.shape,'u1')
        assert unpack(arr.ctypes.data,arr.nbytes,data,len(data))==arr.nbytes
        return arr
    def close(self):
        self.fp.close()
class Movie:
    def __init__(self,k,p,mode):
        w,h=sizes[k]
        self.mode=mode;self.n=0
        if mode.startswith('nv'):
            self.s=sp.Popen(('ffmpeg -v error -nostdin -y -f rawvideo -pix_fmt rgb24 -s '+str(w)+'x'+str(h)+' -r 15 -i - -an -filter_threads 1 -threads 1 -c:v h264_nvenc -preset '+mode[2:]+' -tune hq -rc vbr -b:v 0 -cq 17 -pix_fmt yuv420p -bf 3 -g 30 -forced-idr 1 -spatial-aq 1 -aq-strength 7 -movflags +faststart').split()+[str(p)],stdin=sp.PIPE)
        else:
            import av
            self.av=av
            self.m=av.open(str(p),'w',format='mp4',options={'movflags':'+faststart'})
            self.s=self.m.add_stream('libx264',rate=15)
            self.s.width=w;self.s.height=h;self.s.pix_fmt='yuv420p'
            self.s.codec_context.thread_count=2
            self.s.options={'preset':mode,'crf':'16','g':'30','sc_threshold':'0','bf':'3','keyint_min':'30','x264-params':'open-gop=0:scenecut=0:keyint=30:min-keyint=30'}
    def add(self,rgb):
        if self.mode.startswith('nv'):
            self.s.stdin.write(rgb)
        else:
            f=self.av.VideoFrame.from_ndarray(rgb,format='rgb24')
            f.pts=self.n;f.time_base=Fraction(1,15)
            for pkt in self.s.encode(f):self.m.mux(pkt)
        self.n+=1
    def close(self):
        if self.mode.startswith('nv'):
            self.s.stdin.close()
            assert self.s.wait()==0
        else:
            for p in self.s.encode(None):self.m.mux(p)
            self.m.close()

