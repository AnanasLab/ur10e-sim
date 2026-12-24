"""Only sampled RGB. Use a whitelist of empty source regions before any resampling."""
from register import warp,home,qcam,extra
from layout import *
from functools import lru_cache

# 960x540 photo coordinates at half the native D415 resolution.
# The hands, people, robot, cable loops and the computer screen lie outside.
regions={
'front':(30,3,166,[619,65,674,57,683,72,705,72,711,55,728,53,741,65,771,74,783,102,741,121]),
'wall30':(30,4,82,[642,109,958,1,958,296,903,297,899,332,851,343,849,402,766,395,681,394,669,327,668,285,702,231,699,211,685,191,636,186]),
'wall25':(25,4,82,[656,110,954,32,954,398,870,401,733,404,734,362,673,355,669,307,727,303,785,225,772,190,774,129,682,130]),
'wall20':(20,4,82,[718,121,955,53,956,401,828,398,804,364,750,361,750,307,808,305,855,277,839,189,840,120,727,132]),
'wall10':(10,4,82,[695,210,769,184,769,344,745,344,744,286,697,285]),
'right10':(10,4,82,[822,260,850,247,869,302,956,307,956,377,893,375,825,360]),
'right15':(15,4,82,[747,252,786,227,790,295,876,307,921,211,952,223,955,389,926,391,868,373,752,356]),
'right20':(20,4,82,[678,252,703,230,723,306,811,305,837,238,958,232,958,398,870,404,802,367,682,355]),
'screen15':(15,4,82,[509,209,581,210,596,240,596,327,508,327]),
'screen10':(10,4,82,[568,206,583,206,635,323,567,327]),
'aisle5':(5,4,82,[3,7,243,4,241,192,248,203,248,531,2,532]),
'aisle10':(10,4,82,[2,6,137,6,179,73,179,535,2,537]),
'desk15':(15,4,82,[747,433,889,428,958,427,957,453,921,454,917,438,811,441,803,460,746,460]),
'screen':(0,4,82,[694,207,800,205,801,330,694,330]),
'farwall':(0,4,82,[813,201,935,165,936,275,921,317,895,322,893,284,837,285,835,345,815,340]),
'reartop':(25,4,82,[648,422,831,406,919,424,770,438,762,425,679,427,666,441,638,442]),
'rearright':(20,4,82,[675,429,915,412,956,420,955,437,840,449,837,432,740,436,733,450,676,455]),
'aislewall':(0,4,82,[70,5,142,5,221,115,310,191,310,526,74,526]),
}
def poly(shape,pts,scale):
    m=np.zeros(shape[:2],'u1')
    cv.fillPoly(m,[np.rint(np.float32(pts).reshape(-1,2)*scale).astype('i')],255)
    return m
@lru_cache(None)
def source(key):
    a,c,e,p=regions[key]
    folder=home if a>=25 or c==3 else extra
    im=cv.imread(str(folder/f'view{a:02d}-{c}-{e}.png'))
    assert im is not None and im.shape==(1080,1920,3)
    mask=poly(im.shape,p,2.)
    mask=cv.erode(mask,np.ones((3,3),'u1'))
    im[mask==0]=0
    assert not im[mask==0].any()
    return im,mask
def proof():
    grid=np.full(((len(regions)+3)//4*205,4*283,3),67,'u1')
    for j,key in enumerate(regions):
        im,m=source(key)
        x,y,w,h=cv.boundingRect(m)
        s=min(272/w,174/h);b=cv.resize(im[y:y+h,x:x+w],(max(1,int(s*w)),max(1,int(s*h))),interpolation=cv.INTER_AREA)
        X=j%4*283;Y=j//4*205
        grid[Y:Y+b.shape[0],X:X+b.shape[1]]=b
        cv.putText(grid,key,(X+3,Y+194),cv.FONT_HERSHEY_SIMPLEX,.45,(239,239,239),1,cv.LINE_AA)
    cv.imwrite(str(W/'proof/takes.jpg'),grid,[cv.IMWRITE_JPEG_QUALITY,96])

layers={}
def apply(i,photo,region,gain):
    if i not in (268,269,270,266,451):return
    src=photo.copy()
    shape=src.shape[:2]
    white=np.clip((src.min(2).astype('f')-193.)/50,0,1)
    original=photo.astype('f')*gain
    outf=original.copy()
    logs=[]
    def area(name,pts,axis,coord,base,patches):
        nonlocal outf
        target=poly(shape,pts,2.4)
        weight=np.minimum(1,cv.distanceTransform(target,cv.DIST_L2,3)/4)*white
        combined=np.zeros(shape,'f')
        bg=original*(base/(gain*250))
        for key,dx,dy,mult in patches:
            rgb,m=source(key)
            a,c,_,_=regions[key]
            h=warp(i,axis,coord,a,c)
            h=np.array([[2,0,2*dx],[0,2,2*dy],[0,0,1.]])@h@np.diag([1/2.4,1/2.4,1.])
            def to(v):return cv.warpPerspective(v,h,(shape[1],shape[0]),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
            b=to(rgb).astype('f')*mult
            if axis==2:
                # Match white balance and exposure on the same photographed desk.
                s=rgb[(m>0)&(rgb.min(axis=2)>144)]
                if len(s)>400:
                    median=np.percentile(s,60,axis=0)
                    b*=base/(median*mult)
                    # Preserve printed symbols, keys and mouse. Blend the
                    # neutral desk around them to avoid a polygonal border.
                    if c==3:
                        flat=np.clip((b.min(axis=2)-150)/37,0,1)
                        neutral=base+.25*(b-base)
                        b+=(neutral-b)*flat[:,:,None]
            fade=8 if c==3 else (16 if axis==2 else 38)
            alpha=np.clip((to(cv.distanceTransform(m,cv.DIST_L2,3))-2)/fade,0,1)
            alpha=alpha*alpha*(3-2*alpha)
            combined=alpha+(1-alpha)*combined
            bg+=(b-bg)*alpha[:,:,None]
        if axis!=2:
            def coarse(x):
                z=cv.resize(x,(240,180),interpolation=cv.INTER_AREA)
                return cv.resize(cv.GaussianBlur(z,(0,0),6),(shape[1],shape[0]))
            cm=combined*weight
            avg=coarse(bg*cm[:,:,None]);den=coarse(cm)
            norm=(avg+bg*.03)/(den[:,:,None]+.03)
            bg+=(norm-bg)*(1-combined[:,:,None])
            if name=='projection screen':
                bg=cv.GaussianBlur(bg,(0,0),10)
        outf+=(bg-outf)*weight[:,:,None]
        selected=(region>0)&(target>0)&(white>.95)
        after=outf[selected].mean(1)
        if len(after):
            logs.append(dict(area=name,mask=pts,keys=patches,axis=axis,metres=coord,uncaptured_level=base,n=len(after),transferred=int((combined[selected]>.5).sum()),projected_p05_p50_p95=np.percentile(after,[5,50,95]).round(2).tolist(),before_p05_p50_p95=np.percentile(original[selected].mean(1),[5,50,95]).round(2).tolist()))
    right=[('wall10',0,-10,1.02),('right10',0,-12,1.),('right15',0,-13,1.),('right20',0,-16,1.),('wall20',0,-16,1.),('wall25',0,-16,1.),('wall30',0,-16,1.)]
    back=[('desk15',0,3,.99),('rearright',0,3,1.),('reartop',0,3,1.)]
    if i==270:
        area('right wall',[382,1,696,1,695,255,666,257,600,245,488,233,388,201],0,-3.78,158,right)
        area('far desk',[319,281,546,232,645,225,669,249,543,278,443,303,329,339],2,-.10,185,back)
        area('near desk',[407,372,682,253,799,269,799,305,709,340,731,352,536,457,411,389],2,-.11,190,[('front',9,17,.93)])
    if i==269:
        area('rear wall',[492,70,710,0,799,0,799,258,751,273,579,220,499,217],0,-3.78,150,[('farwall',0,0,.98)]+right)
        area('rear desk',[495,316,798,282,799,333,547,364],2,-.10,185,back)
        area('front desk',[599,413,799,382,799,566,605,433],2,-.11,190,[('front',9,17,.93)])
    if i==268:
        area('projection screen',[460,72,642,62,634,199,458,211],1,-9.08,174,[('screen15',0,-2,1.),('screen10',0,-2,1.),('screen',0,-2,1.)])
        area('far wall',[643,50,799,0,799,218,631,216],0,-3.78,151,[('farwall',0,-3,1.)]+right)
        area('far desks',[429,215,799,210,798,416,651,400,517,277,432,275],2,-.10,181,back)
    if i==451:
        area('side wall and column',[430,0,799,0,799,356,731,343,719,422,660,441,580,403,566,334,611,315,443,258],0,1.03,151,[('aislewall',0,0,1.03),('aisle5',0,0,1.03),('aisle10',0,0,1.03)])
    if i==266:
        area('side wall',[204,0,446,0,466,350,393,443,209,452],0,1.03,157,[('aislewall',0,0,1.03),('aisle5',0,0,1.03),('aisle10',0,0,1.03)])
    layers[str(i)]=logs
    # Gain is applied by the renderer once.
    photo[:]=np.uint8(np.clip(outf/gain+.5,0,255))
if __name__=='__main__':proof()
