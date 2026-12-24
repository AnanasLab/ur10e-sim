"""Independent four-view renders of each lane. No tiling, spatial reduction or reuse.

Called by batch.py from Isaac, and also by native.py from the CPython client.
Images and poses live in an anonymous shared CPU buffer; each fence completes
before the next action. No image files are created in a measured loop.
"""
from pathlib import Path
from multiprocessing.connection import Connection
import sys, os, gc, mmap, socket, hashlib, subprocess, traceback
import numpy as np
from time import perf_counter as clock
from sorbonne.model import RIG
from sorbonne.paths import ROOT, RESULT

# 20 moving robot links, 32 pieces. UHD stride is the sum of the four RGB grids.
SHAPES={k:(r['size'][1],r['size'][0],3) for k,r in RIG.items()}
def layout(n):
    return int(n*(4*7*52+sum(np.prod(size) for size in SHAPES.values())))
def attach(fd,n):
    memory=mmap.mmap(fd,layout(n))
    k=0
    q=np.ndarray((n,52,7),dtype=np.float32,buffer=memory)
    k+=q.nbytes
    rgb={}
    for name,size in SHAPES.items():
        rgb[name]=np.ndarray((n,*size),dtype=np.uint8,buffer=memory,offset=k)
        k+=rgb[name].nbytes
    assert k==len(memory)
    return memory,q,rgb

def server(fd,channel,n,start,step,quality,engine):
    from sorbonne.render import Renderer
    from sorbonne.model import objects, cameras, last, fk
    from sorbonne import Config
    from tests.benchmark import target
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation as R
    import cv2
    cv2.setNumThreads(1)
    memory,data,images=attach(fd,n)
    os.close(fd)
    conn=Connection(channel)
    backend=None
    try:
        cfg=Config(engine=engine,quality=quality,seed=1209,chess=True,led=True)
        setup,_=target()
        specs=objects(cfg,setup)
        static={k:{'pose':v['pose']}for k,v in specs.items()if v['fixed']}
        names=list(last(fk(np.asarray(setup["q"]),setup['pre'])))
        pieces=sorted(k for k in specs if not specs[k]['fixed'])
        assert (len(names),len(pieces))==(20,32)
        backend=Renderer(SimpleNamespace(cfg=cfg,quality=quality,led=True))
        backend.reset(specs)
        lanes=np.arange(start,n,step,dtype='i')
        H=np.tile(np.eye(4),(len(lanes),52,1,1))
        offsets=[]
        for i in lanes:
            m=np.eye(4)
            m[:2,3]=[((int(i)%32)-15.5)*.0007, ((int(i)//32)-7.5)*.0007]
            offsets.append(dict.fromkeys(SHAPES,m))
        conn.send((True,('ready',len(lanes))))
        while True:
            try:token=conn.recv()
            except EOFError:break
            if token<0:break
            raw=data[lanes]
            H[:,:,:3,:3]=R.from_quat(raw[:,:,3:].reshape(-1,4)).as_matrix().reshape(len(lanes),52,3,3)
            H[:,:,:3,3]=raw[:,:,:3]
            for a,lane in enumerate(lanes):
                links=dict(zip(names,H[a,:20]))
                obj=dict(static)
                obj.update((k,{'pose':t})for k,t in zip(pieces,H[a,20:]))
                cams=cameras(links,offsets[a] if token==0 else None)
                pin,rgb,times=backend.capture(links,cams,obj)
                assert len(rgb)==4
                for k,frame in rgb.items():
                    assert frame.dtype==np.uint8 and frame.shape==SHAPES[k]
                    images[k][lane]=frame
                del pin,rgb,frame
            conn.send((True,(token,4*len(lanes))))
    except BaseException:
        detail=traceback.format_exc()
        print(detail,flush=True)
        try:conn.send((False,detail))
        except OSError:pass
        raise
    finally:
        if backend is not None:backend.close()
        conn.close()

class ViewPool:
    def __init__(self,n,workers,quality,engine,out,thread_limit=0):
        self.n=n;self.workers=w=min(n,workers)
        self.token=0;self.total=0;self.engine=engine;self.quality=quality
        self.last_digest={};self.refs={}
        self.ps=[];self.connections=[];self.out=out
        self.min_std=999.; self.max_mae=0.;self.max_repeat=0.
        self.digests={};self.unique={}
        self.threads=thread_limit or max(1,min(6,30//w))
        self.fd=os.memfd_create('sorbonne-multiview',0)
        os.ftruncate(self.fd,layout(n))
        self.memory,self.data,self.images=attach(self.fd,n)
        self.owners=[]
        env={k:os.environ[k]for k in ('HOME','USER','LOGNAME','LANG','LC_ALL','XDG_RUNTIME_DIR','CUDA_VISIBLE_DEVICES') if k in os.environ}
        env.update(PATH='/usr/local/bin:/usr/bin:/bin',PYTHONPATH=str(ROOT),
                   OMP_NUM_THREADS=str(self.threads),OMP_THREAD_LIMIT=str(self.threads),OMP_WAIT_POLICY='PASSIVE',
                   MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
        py=os.environ.get('SORBONNE_VENV',str(ROOT/'.venv'))+'/bin/python'
        try:
            for rank in range(w):
                l,r=socket.socketpair()
                cmd=[py,'-u',str(Path(__file__).resolve()),str(self.fd),str(r.fileno()),str(n),str(rank),str(w),quality,engine]
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,pass_fds=(self.fd,r.fileno()))
                r.close()
                self.ps.append(proc)
                self.connections.append(Connection(l.detach()))
                self.owners.append(proc.pid)
            assert sum(self.receive(c)[1]for c in self.connections)==n
        except BaseException:
            self.close()
            raise
    def receive(self,c):
        if not c.poll(300):raise TimeoutError('No valid RGB response after 300 s')
        ok,result=c.recv()
        if not ok:raise RuntimeError(result)
        return result
    def render(self,robot,pieces,challenge=False):
        self.data[:,:20]=robot
        self.data[:,20:]=pieces
        self.token+=1
        tag=0 if challenge else self.token
        for c in self.connections:c.send(tag)
        count=0
        for c in self.connections:
            token,num=self.receive(c)
            assert token==tag
            count+=num
        assert count==4*self.n
        self.total+=count
    @staticmethod
    def sample(x):return np.ascontiguousarray(x[:,6::13,6::13,:])
    @staticmethod
    def signature(img):return hashlib.sha256(img.tobytes()).hexdigest()[:20]
    def challenge(self,robot,pieces):
        self.render(robot,pieces,True)
        for k,rgb in self.images.items():
            val=self.sample(rgb)
            self.unique[k]=len(set(self.signature(a)for a in val))
        assert min(self.unique.values())==self.n,self.unique
    def inspect(self,frame):
        refs={}
        if frame in (1,8,15):
            f=RESULT/'bench'/self.engine/self.quality/'motion'/f'{frame:02d}.npz'
            with np.load(f,allow_pickle=False)as data:
                refs={k:data[k][6::13,6::13,:].astype(np.int16) for k in SHAPES}
        for k,rgb in self.images.items():
            for lo in range(0,self.n,16):
                tiny=self.sample(rgb[lo:lo+16])
                mn=float(tiny.std(axis=(1,2,3)).min())
                self.min_std=min(mn,self.min_std)
                assert mn>8
                if refs:
                    e=float(np.max(np.abs(tiny-refs[k]).mean(axis=(1,2,3))))
                    self.max_mae=max(e,self.max_mae)
                    assert e<10.,(frame,k,lo,e)
                for i,img in enumerate(tiny):
                    self.digests.setdefault((k,lo+i),set()).add(self.signature(img))
            if frame==15:self.last_digest[k]=self.sample(rgb)
    def verify_end(self):
        for k,rgb in self.images.items():
            now=self.sample(rgb)
            delta=np.abs(now.astype('i2')-self.last_digest[k])
            self.max_repeat=max(self.max_repeat,float(delta.mean(axis=(1,2,3)).max()))
        assert self.max_repeat<8.
    def report(self):
        distinct=min(map(len,self.digests.values()))
        assert len(self.digests)==4*self.n and distinct>=12
        return dict(n=self.n,workers=self.workers,threads=self.threads,quality=self.quality,
             frame_bytes=layout(1)-4*7*52,min_std=self.min_std,min_distinct=distinct,
             unique_challenge=self.unique,worst_sparse_mae=self.max_mae,max_repeat=self.max_repeat,
             images_with_warmup_and_challenge=self.total,pids=self.owners)
    def close(self):
        for c in self.connections:
            try:c.send(-1)
            except OSError:pass
        for c in self.connections:c.close()
        for p in self.ps:
            try:p.wait(timeout=45)
            except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=15)
        self.images={};self.data=None
        self.memory.close();os.close(self.fd)
        assert all(p.returncode==0 for p in self.ps),[p.returncode for p in self.ps]

if __name__=="__main__":
    server(*map(int,sys.argv[1:6]),*sys.argv[6:8])

