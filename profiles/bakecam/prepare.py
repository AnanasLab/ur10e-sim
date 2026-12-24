from replay import *
cv.setNumThreads(3)
for mode in ('raw','difix','hybrid'):
    dest=data/('sensor_'+mode);dest.mkdir(exist_ok=True)
    for k in keys[:3]:
        fn=optics(k)
        if k=='shoulder_down' and mode=='hybrid':continue
        for key in ([k] if k!='shoulder_down' else sorted(t for t in read(data/'views.json')if t.startswith('a'))):
            a=fn(np.load(data/('difix' if mode=='hybrid' else mode)/(key+'.npy')),None)
            if mode=='hybrid':
                learn=np.load(data/(k+'_plate.npy'))
                b=learn[:,:,:3].copy()
                # Visitors move independently of the mechanism. Take a single prior
                # exposure in the visitor region to avoid median ghosts.
                if k=='left':
                    single=cv.cvtColor(cv.imread(str(data/k/'75.jpg')),cv.COLOR_BGR2RGB)
                    thumb('single',single)
                    area=np.zeros_like(b[:,:,0])
                    cv.fillPoly(area,[np.array([[400,0],[655,0],[664,162],[424,193]])],255)
                    b=cv.blendLinear(single,b,area.astype('f')/255,1-area.astype('f')/255)
                missing=np.uint8(learn[:,:,3]<4)
                d,j=cv.distanceTransformWithLabels(missing,cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
                b[missing>0]=b[missing==0][j[missing>0]-1]
                alpha=cv.GaussianBlur(np.float32(np.clip((44-d)/19,0,1)),(9,9),2)
                a=cv.blendLinear(b,a,alpha,1-alpha)
                thumb(k+'combined',a)
            np.save(dest/(key+'.npy'),a)
    print(mode,flush=True)
# Textured proxy outside the enclosure. Clamp at the last clean scanline
# above the acrylic edge so no fingers, board or pieces enter its texture.
a=cv.cvtColor(cv.imread(str(ROOT/'proof/shoulder_down0.jpg')),cv.COLOR_BGR2RGB)
alpha=np.zeros(a.shape[:2],'u1')
cv.fillPoly(alpha,[np.array([[268,392],[270,328],[335,266],[358,192],[381,174],[378,95],[459,25],[687,48],[678,270],[753,225],[853,204],[918,205],[1019,232],[1141,312],[1148,196],[1165,195],[1159,141],[1170,122],[1206,100],[1255,85],[1298,78],[1306,85],[1318,194],[1768,211],[1772,239],[1738,307],[1756,321],[1708,497],[293,475]])],255)
alpha=cv.GaussianBlur(alpha,(9,9),1.9)
x=np.arange(a.shape[1])
y=np.int32(365+.0305*x)
a[y[:,None]+np.arange(180)[None,:],x[:,None]]=a[y,x][:,None]
np.save(data/'proxy.npy',np.dstack((a,alpha)))
thumb('proxy',np.uint8(a*(alpha[:,:,None]/255)))
print('texture ready')
