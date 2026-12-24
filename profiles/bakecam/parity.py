from quality import *
from stream import Stream
cv.setNumThreads(2)
h=Stream(cfg,specs,{k:optics(k) for k in keys})
try:
    err={}
    for k in keys:
        h.h.active=(k,)
        records=[]
        for i in indices:
            l,t,o=pose(i,k); h.begin(l,t,o)
            p=dest/f'{k}-{i}-'
            f=np.load(str(p)+'bare.npy')
            a=h.finish({k:f})[k]
            target=np.load(str(p)+'hybrid.npy')
            d=cv.absdiff(a,target)
            mask=np.load(str(p)+'mask.npy')
            records.append([float(d.max()),float(d.mean()),float(cv.norm(d,cv.NORM_INF,mask=mask))])
        err[k]=dict(max=np.max(records,0).tolist(),mean=np.mean(records,0).tolist(),n=len(records))
        print(k,err[k],flush=True)
    write(ROOT/'reports/parity.json',err)
finally:h.close()
