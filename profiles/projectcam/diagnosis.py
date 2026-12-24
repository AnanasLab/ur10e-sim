"""Spatial analysis of residuals. Only aggregated differences leave this job."""
from test import *
cv.setNumThreads(2)
s=Stream(cfg,specs,{k:optics(k)for k in keys})
angles=np.rad2deg(np.load(Z/'data/angles.npy'))
d=read(W/'reports/quality.json')
result={}
try:
    for mode in ('left','right','shoulder_down'):
        groups={}
        for row in d['detail']:
            if row['mode']!=mode:continue
            i=row['i']
            path=Z/f'runs/check/{mode}-{i}-'
            new=render(s,mode,i)[::5,::5]
            old=np.load(str(path)+'live.npy')[::5,::5]
            bg=np.load(str(path)+'mask.npy')[::5,::5]==0
            ref=np.load(str(path)+'ref.npy')[::5,::5]
            h,w=bg.shape
            y,x=np.indices((h,w));x=x/w;y=y/h
            if mode=='right':
                flag=(x>.69)&(y>.18)
                parts={'outer_right':flag,'other':~flag}
            elif mode=='left':
                flag=(x<.345)&(y>.46)
                parts={'lower_left':flag,'other':~flag}
            else:
                p='angle_gt_15' if angles[i]>15 else 'angle_le_15'
                flag=x>.625
                parts={p+'_right':flag,p+'_other':~flag}
            for k,subset in parts.items():
                m=bg&subset
                if m.sum():
                    a=np.array([m.sum(),cv.absdiff(new,ref)[m].sum()/3,cv.absdiff(old,ref)[m].sum()/3, new[m].sum()/3, ref[m].sum()/3])
                    groups[k]=groups.get(k,0)+a
        result[mode]={k:[int(v[0])]+np.round(v[1:]/v[0],3).tolist()for k,v in groups.items()}
    print(result)
    write(W/'reports/regions.json',result)
finally:s.close()
