"""Storage readers. Verify zero gaps/overlaps and preserve pixel weighting."""
from source6 import *
from pixels import Masks
from collections import OrderedDict
import os
from fractions import Fraction
groups=OrderedDict(all=tuple(range(12)),work=tuple(range(1,12)),background=(0,),chess=(1,2,3,4),board=(1,),pieces=(2,3),clock=(4,),table=(5,),walls=(6,11),frame=(7,10),robot=(8,9))
class Batch:
    def __init__(self,base):
        self.base=Path(base)
        self.report=load(self.base/'report.json')
        self.n=self.report['run']['nframes']
        self.offset=self.report['run']['offset']
        self.rows={k:sorted([v for v in self.report['workers']if v['camera']==k],key=lambda x:x['start'])for k in cams}
        for k,rows in self.rows.items():
            assert rows[0]['start']==self.offset and rows[-1]['end']==self.offset+self.n
            assert all(v['end']==w['start'] for v,w in zip(rows,rows[1:]))
    def read(self,k,field):
        x=[]
        for r in self.rows[k]:
            with np.load(self.base/(r['tag']+'.npz'))as f:y=f[field]
            assert len(y)==r['end']-r['start']
            x.append(y)
        return np.concatenate(x)
    def all(self,field):return np.stack([self.read(k,field)for k in cams])
    def masks(self,k):
        return Reader(self,k)
    def movie(self,k):return self.base/self.report['video'][k]['file']
class Reader:
    def __init__(self,c,k):
        self.files=[];self.checks=c.read(k,'checks')
        self.start=np.array([r['start'] for r in c.rows[k]])
        self.offset=c.offset
        for rec in c.rows[k]:
            path=c.base/(rec['tag']+'.zst')
            self.files.append(Masks(path,k,False))
            ends=self.checks[rec['start']-c.offset:rec['end']-c.offset,2:]
            assert ends[0,0]==0 and (np.sum(ends[:-1],axis=1)==ends[1:,0]).all()
            assert ends[-1].sum()==path.stat().st_size
    def read(self,n):
        slot=np.searchsorted(self.start,n,side='right')-1
        pos,count=self.checks[n-self.offset,2:]
        return self.files[slot].read(int(pos),int(count))
    def close(self):
        for f in self.files:f.close()
def compact(row):
    n,sa,ss,r,g,b=map(int,row)
    return dict(pixels=n,absolute=sa,squared=ss,mae=sa/(3*n) if n else None,rmse=(ss/(3*n))**.5 if n else None,
                bias=[r/n,g/n,b/n] if n else None)
def aggregate(x):
    totals=x.reshape(-1,12,6).sum(axis=0)
    return {g:compact(totals[list(c)].sum(0))for g,c in groups.items()}
def read_images(path,begin=0,stop=N):
    import av
    with av.open(str(path))as c:
        v=c.streams.video[0];v.thread_count=2
        assert v.average_rate==15,(v.average_rate,path)
        step=int(1/v.time_base/15);start=v.start_time
        assert step*v.time_base==Fraction(1,15)
        if begin:c.seek(begin*step+start,stream=v,backward=True)
        n=begin
        for f in c.decode(v):
            pos=f.pts-start
            if pos<begin*step:continue
            assert pos==n*step,(pos,n*step)
            yield f
            n+=1
            if n>=stop:break
        assert n==stop,(n,stop)

