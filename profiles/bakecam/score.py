from quality import *
from hybrid import matref
from collections import defaultdict
cv.setNumThreads(2)
T=np.load(data/'shoulder_down_T.npy')
orig=cv.cvtColor(cv.imread(str(ROOT/'proof/shoulder_down0.jpg')),cv.COLOR_BGR2RGB)
def local(i):
    H=matref(T[i])@np.linalg.inv(matref(T[0]))
    return H@np.array([[1,0,1449-45],[0,1,282-45],[0,0,1.]])
def crop(a,H):
    return cv.warpPerspective(a,H,(90,90),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)
def g(a):return cv.cvtColor(a,cv.COLOR_RGB2GRAY)
def cc(im,ref,border=4):
    p=cv.matchTemplate(g(im),g(ref)[border:-border,border:-border],cv.TM_CCOEFF_NORMED)
    _,best,_,pt=cv.minMaxLoc(p)
    return [best,pt[0]-border,pt[1]-border]
def stats(a,b,m):
    d=cv.absdiff(a,b)
    return [float(np.mean(z)) for z in [cv.mean(d)[:3],cv.mean(d,mask=cv.compare(m,0,cv.CMP_EQ))[:3],cv.mean(d,mask=m)[:3]]]
def frame(k,i,m):return np.load(dest/f'{k}-{i}-{m}.npy')
def run():
    report={};detail=[];valid=[];checks=[]
    logo=crop(orig,local(0))
    for k in keys:
        for i in indices:
            ref=frame(k,i,'ref');m=frame(k,i,'mask')
            row=dict(k=k,i=i,bg=int(np.sum(m==0)),n=m.size)
            detail.append(row)
            active=False
            if k=='shoulder_down':
                H=local(i);roi=crop(ref,H)
                v=cc(roi,logo,18)
                active=bool(np.all(crop(np.uint8(m==0),H))) and v[0]>.40
                if active:
                    s=dict(i=i,ref=v)
                    checks.append(s)
            for name in ('live','raw','difix','hybrid','bare'):
                a=frame(k,i,name)
                row[name]=stats(a,ref,m)
                if active:
                    roi2=crop(a,H)
                    s[name]=cc(roi2,roi,14)
            if k=='shoulder_down' and i in (15100,24052,24109,24125):
                print(k,i,active,v,flush=True)
        print(k,'ok',flush=True)
    for subset,group in [('all',indices),('clip',clip),('spread',sample)]:
        summary=report[subset]={}
        for k in (*keys,'all'):
            rows=[r for r in detail if r['i']in group and (r['k']==k or k=='all')]
            w=np.array([[r['n'],r['bg'],r['n']-r['bg']] for r in rows])
            q=summary[k]=dict(count=len(rows),frac=w[:,1].sum()/w[:,0].sum())
            for name in ('live','raw','difix','hybrid','bare'):
                q[name]=[round(float(a),4) if b else None for a,b in zip((np.array([r[name] for r in rows])*w).sum(axis=0)/np.maximum(1,w.sum(axis=0)),w.sum(axis=0))]
    report['monitor']=dict(n=len(checks),details=checks)
    if checks:
        for name in ('live','raw','difix','hybrid','ref'):
            z=np.array([s[name] for s in checks]);report['monitor'][name]=np.median(z[:,0]).item()
        report['monitor']['offset_median']=np.median(np.linalg.norm(np.array([s['ref'][1:]for s in checks]),axis=1)).item()
    report.update(sample=sample,frames=clip,columns=['all','background','stand_robot'])
    track=[cv.perspectiveTransform(np.float32([[[45,45]]]),local(i))[0,0].round().astype(int).tolist() for i in clip]
    write(ROOT/'reports/logo.json',track)
    write(ROOT/'reports/quality.json',report)
    write(ROOT/'reports/detail.json',detail)
    print(report['all']['all'],len(checks))
if __name__=='__main__':run()
