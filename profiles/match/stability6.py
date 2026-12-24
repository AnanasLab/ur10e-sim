"""Sample identical poses across fresh renderers with/without an extra ID draw."""
from index6 import *
from scene6 import Rig, Reference
from pixels import compare, rgb_hash
import cv2 as cv
import sys
def diff(a,b):
    v=cv.absdiff(a,b)
    return dict(mae=float(v.mean()),maximum=int(v.max()),n=int(v.size),changed=int(np.count_nonzero(v)))
def summarize(rows):
    return dict(n=len(rows),mae=float(np.average([v['mae'] for v in rows], weights=[v['n']for v in rows])),
                max_mae=max(v['mae']for v in rows),max_channel=max(v['maximum']for v in rows),
                changed_fraction=sum(v['changed']for v in rows)/sum(v['n']for v in rows))
def run(out):
    cv.setNumThreads(1)
    orig=Batch('render-1')
    sample=sorted({0,259,4226,4227,9530,18582,19091,19092,25780,25869,*map(int,np.linspace(0,N-1,40))})
    report={}
    for k in cams:
        rgb=Rig(k,masks=False)
        # Reproduce the sequence of colour captures for a worker.
        for j in range(10):rgb.frame(73*j)
        frames=[rgb.frame(n).copy()for n in sample]
        rgb.close()
        prod=Rig(k,masks=True)
        for j in range(10):prod.frame(73*j);prod.labels()
        masks=orig.masks(k);prior=orig.read(k,'metrics')
        ref=Reference(k);a=[];b=[];c=[];delta=0
        for n,im in zip(sample,frames):
            delivered=prod.frame(n).copy();actual=prod.labels()
            mask=masks.read(n)
            delta=max(delta,np.count_nonzero(mask!=actual))
            second=prod.frame(n).copy()
            a.append(diff(im,delivered));b.append(diff(delivered,second))
            real=ref.read(n)
            counts=compare(delivered,real,mask)
            c.append(abs(int(counts[:,1].sum())-int(prior[n,:,1].sum()))/im.size)
        ref.close();masks.close();prod.close()
        report[k]=dict(frames=sample,same_poses_without_vs_with_masks=summarize(a),repeat_same=summarize(b),max_changed_mask_ids=int(delta),max_archived_mae_shift=max(c))
        print(k,{p:q for p,q in report[k].items()if p!='frames'},flush=True)
    write(out,report)
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'stability.json')
