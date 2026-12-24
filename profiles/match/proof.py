from scene6 import *
import argparse
def verify_mask(rig,mask):
    from tools.masks import mask as independent
    links,cs,obj=rig.pose
    spec=dict(rig.spec,rocker=dict(kind='box'))
    for k,x in obj.items():spec[k]=dict(spec[k],pose=x['pose'])
    ref=independent(dict(links=links,cams=cs,specs=spec),rig.meshes,rig.k)[0]>0
    est=mask>0
    iou=float((ref&est).sum()/(ref|est).sum())
    return dict(iou=iou,different=int(np.sum(ref!=est)),pixels=mask.size)
def one(k,path,frames):
    root=Path(path);root.mkdir(exist_ok=True,parents=True)
    rig=Rig(k,retain=True);source=Reference(k)
    print(k,rig.dev.driver,len(rig.dev.owners),flush=True)
    items=[];imgs=[]
    t0=time.perf_counter()
    for j,fr in enumerate(frames):
        sim=rig.frame(fr)
        mask=rig.labels()
        assert set(np.unique(mask))<=set(range(12))
        real=source.read(fr);w,h=sizes[k]
        assert real.shape==sim.shape==(h,w,3)
        diff=cv.absdiff(real,sim)
        def avg(m):return round(float(np.mean(cv.mean(diff,mask=np.uint8(m))[:3])),4)if np.any(m)else None
        info=dict(k=k,i=fr,overall=round(float(diff.mean()),4),work=avg(mask>0),background=avg(mask==0),
                  fg=float(np.mean(mask>0)),classes=np.bincount(mask.flatten(),minlength=12),board=avg((mask>0)&(mask<5)))
        if j in (0,2,4):
            info['mask_check']=verify_mask(rig,mask)
            print(k,fr,info['overall'],info['work'],info['background'],round(info['fg'],3),info['mask_check'],flush=True)
        repeated=rig.frame(fr)
        info['state_delta']=np.max(cv.absdiff(sim,repeated))
        items.append(info)
        height=round(400*h/w)
        def scale(im):return cv.resize(im,(400,height),interpolation=cv.INTER_AREA)
        region=scale(np.uint8(mask>0)*255)
        demo=scale(sim)
        tint=demo.copy()
        tint[region<128]=(tint[region<128]*.22).astype('u1')
        tint[cv.Canny(region,70,140)>0]=[110,245,184]
        pic=np.hstack([scale(real),demo,tint])
        cv.putText(pic,str(fr),(8,18),0,.52,(255,255,255),2,cv.LINE_AA)
        if j<9:imgs.append(pic)
        if j in (0,2,4,len(frames)-1):
            for tag,im in [('real',real),('render',sim),('mask',np.repeat(mask[:,:,None]*20,3,axis=2))]:
                assert cv.imwrite(str(root/f'{k}-{fr}-{tag}.png'),im[:,:,::-1])
    print(k,'done',len(items),round(time.perf_counter()-t0,3),'s',flush=True)
    for n in range(0,len(imgs),3):
        assert cv.imwrite(str(root/f'{k}-{n}.jpg'),np.vstack(imgs[n:n+3])[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,93])
    write(root/(k+'.json'),items)
    rig.close();source.close()
if __name__=='__main__':
    meta=load(Path('path/trace.json'))
    def lift(n,t=0):
        z=meta['moves'][n-1]['moves'][t]
        return (z['lift']+z['land'])//2
    frames=[0,lift(1),meta['moves'][0]['button'],lift(6),lift(19,1),18582,lift(38),lift(50,1),N-1,4226,4227,19091,19092]
    for k in sys.argv[2:] or cams:one(k,sys.argv[1],frames)

