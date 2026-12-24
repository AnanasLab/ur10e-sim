from replay import *
cv.setNumThreads(3)
c=gl.create_standalone_context(require=430,backend='egl')
mask=Matte(c,cfg,specs,{k:optics(k)for k in keys})
print(mask.names,flush=True)
for k in keys:
    l,t,o=pose(15100,k);mask.pose(l,o);mask.draw(k,t[k]);m=mask.get(k)
    print(k,np.bincount(m.ravel()),flush=True)
    thumb(k+'seg',np.uint8(np.array([[0,0,0],[150,70,20],[255,255,255],[220,90,90],[20,110,200],[140,150,130],[170,100,170],[30,190,110],[255,160,50],[100,80,40],[255,255,100],[120,90,190]])[m]))
for k in keys[:2]:
    stack=[];valid=[]
    for p in sorted((data/k).glob('*.jpg')):
        l,t,o=pose(int(p.stem),k)
        mask.pose(l,o);mask.draw(k,t[k]);m=mask.get(k)
        keep=cv.dilate(np.uint8((m==8)|(m==9)),np.ones((51,51),'u1'))==0
        stack.append(cv.cvtColor(cv.imread(str(p)),cv.COLOR_BGR2RGB));valid.append(keep)
    images=np.stack(stack);use=np.stack(valid);count=use.sum(0)
    # Robust reference per pixel. Estimate a median of unoccluded samples only.
    bg=np.zeros_like(images[0])
    for y in range(0,len(bg),32):
        sl=slice(y,y+32);u=use[:,sl];src=images[:,sl].copy()
        src[~u]=255
        src.sort(axis=0)
        bg[sl]=np.take_along_axis(src,count[sl][None,:,:,None]//2,axis=0)[0]
    bg[count==0]=0
    np.save(data/(k+'_plate.npy'),np.dstack((bg,count.astype('u1'))))
    thumb(k+'plate',bg)
    print(k,images.shape,np.mean(count>0),flush=True)

