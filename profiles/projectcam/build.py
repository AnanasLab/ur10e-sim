"""Bake only selected scan surfaces in UR Base. No recording/JPEG or person is sampled at runtime."""
from layout import *
from functools import lru_cache
import math
cv.setNumThreads(3)
F=-.847
@lru_cache(maxsize=6)
def source(i):return img(i)
assets={}
texdata={}
log={}
def tex(name,image,info):
    assert image.ndim==3 and image.shape[2] in [3,4]
    texdata[name]=np.ascontiguousarray(image[:,:,[2,1,0,3] if image.shape[2]==4 else [2,1,0]])
    log[name]=info
    return name
def unwarp(i,pts,w,h):
    uv=np.float32(pts).reshape(4,2)
    a=cv.getPerspectiveTransform((uv+.5)*2.4-.5,np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
    return cv.warpPerspective(source(i),a,(w,h),flags=cv.INTER_CUBIC)
def extract(name,i,pts,w=512,h=512):
    if len(pts)==4:
        a,b,c,d=pts;pts=[a,b,c,b,c,d,a,d]
    return tex(name,unwarp(i,pts,w,h),dict(file=cameras[i-1]['name'],quad=pts))
def silhouette(name,i,poly):
    # The crop includes no pixels outside the outlined object, even in mip levels.
    p=np.int32((np.float32(poly).reshape(-1,2)+.5)*2.4)
    x,y,w,h=cv.boundingRect(p);mask=np.zeros((h,w),'u1')
    cv.fillPoly(mask,[p-[x,y]],255,lineType=cv.LINE_AA)
    bgr=source(i)[y:y+h,x:x+w].copy();bgr[mask==0]=0
    return tex(name,np.dstack((bgr,mask)),dict(file=cameras[i-1]['name'],polygon=poly))
def calibrated(i,xyz,w,h):
    proj=K[i-1]@V[i-1,:3,:]
    pts=(proj@np.c_[xyz,np.ones(4)].T).T
    return unwarp(i,(pts[:,:2]/pts[:,2:]+.5)/2.4-.5,w,h)
def q(p,clr=255,t='solid',uv=None):
    if uv is None:uv=[[0,0],[1,0],[1,1],[0,1]]
    c=np.array(clr)
    if c.ndim==0:c=np.array([clr]*3)
    if c.shape==(3,):c=np.tile(c,(4,1))
    v=np.c_[p,uv,c/255.]
    assets.setdefault(t,[]).append(v[[0,1,2,0,2,3]])
def alongx(x,ya,yb,zt,zb):return [[x,ya,zt],[x,yb,zt],[x,yb,zb],[x,ya,zb]]
def alongy(y,xa,xb,zt,zb):return [[xa,y,zt],[xb,y,zt],[xb,y,zb],[xa,y,zb]]
def plane(z,xa,xb,ya,yb):return [[xa,ya,z],[xb,ya,z],[xb,yb,z],[xa,yb,z]]
def box(p,d,col,top=None):
    a,b,c=np.array(p)-np.array(d)*.5
    x,y,z=np.array(p)+np.array(d)*.5
    col=np.array(col)
    q(plane(z,a,x,b,y),col if top is None else top)
    q(plane(c,a,x,b,y),col*.58)
    q(alongx(a,b,y,z,c),col*.72)
    q(alongx(x,b,y,z,c),col*.88)
    q(alongy(b,a,x,z,c),col*.8);q(alongy(y,a,x,z,c),col*.94)
def tube(p0,p1,r,col,n=14,r2=None):
    p0=np.array(p0);p1=np.array(p1);axis=p1-p0;axis/=np.linalg.norm(axis)
    s=np.cross(axis,[1,0,0] if abs(axis[0])<.9 else [0,1,0]);s/=np.linalg.norm(s)
    u=np.cross(s,axis)
    a=np.linspace(0,2*np.pi,n+1)
    ns=np.outer(np.sin(a),s)+np.outer(np.cos(a),u)
    c=np.outer(.78+.18*(ns@[-.7,.6,.35])+.09*np.cos(4*a),np.broadcast_to(col,(3,)))
    b=p0+r*ns;d=p1+(r if r2 is None else r2)*ns
    for j in range(n):
        q([b[j],b[j+1],d[j+1],d[j]],c[[j,j+1,j+1,j]])
        q([d[j],d[j+1],p1,p1],col)
        q([b[j],b[j+1],p0,p0],np.array(col)*.8)
shade=np.ones((2048,1024),'f')
def shadow(x,y,rx,ry,power):
    u,v=int((x+4)*200),int((y+9)*200)
    w,h=int(2*rx*200),int(2*ry*200)
    a,b=max(0,u-w),max(0,v-h);c,d=min(1024,u+w),min(2048,v+h)
    if c<=a or d<=b:return
    g=np.exp(-1.5*((np.arange(a,c)-u)/(rx*200))**2)
    f=np.exp(-1.5*((np.arange(b,d)-v)/(ry*200))**2)
    shade[b:d,a:c]*=(1-power*np.outer(f,g))
def setup():
    tex('solid',np.full((2,2,3),255,'u1'),{})
    carpet=unwarp(208,[273,141,518,141,518,382,273,382],512,512)
    # Equalize low-frequency light falloff inside the sample, then mirror tile.
    avg=cv.blur(carpet,(99,99))
    part=np.uint8(np.clip(carpet.astype('f')-avg+np.array([115,117,118]),0,255))
    part=np.hstack([part,part[:,::-1]])
    tex('carpet',np.vstack([part,part[::-1]]),dict(file=cameras[207]['name'],rect=[273,141,518,382]))
    extract('partition',379,[266,181,469,185,463,432,271,441],560,734)
    extract('dell',324,[309,77,538,67,536,133,317,140],632,181)
    extract('screen',278,[591,104,794,104,794,235,581,231],512,330)
    extract('award',275,[558,346,663,348,663,476,559,460],300,380)
    extract('ceiling',293,[15,2,334,2,327,107,19,99],780,258)
    extract('surface',270,[513,392,570,371,598,383,541,411],200,100)
    extract('green',289,[400,484,432,479,445,501,407,509],136,76)
    extract('deskbox',288,[47,413,123,409,163,447,77,461],268,162)
    extract('paper',289,[450,521,536,512,584,538,477,553],342,103)
    extract('fabric',271,[704,400,772,410,763,462,700,450],192,148)
    extract('wall',278,[174,185,254,188,246,422,184,420],210,550)
    # Register independent pictures of the lettering on a common plane. The
    # stand's camera occludes the upper left in view 292 and the right in 293.
    p=alongx(-3.625,-1.554,.286,.706,-.147)
    a=calibrated(293,p,1280,590);b=calibrated(292,p,1280,590)
    # The two non-rectangular corners contain hardware in the original views.
    # No image outside the three colored boards is referenced by the mesh.
    yy,xx=np.indices(a.shape[:2]);mat=b.copy()
    # Keep whole letters on the same exposure. Place the seam in the gap before X.
    boundary=704
    left=(xx<boundary)&(yy<196)
    mat[left]=a[left]
    # Remove the thin pale wall edge at the top corner of the orange panel.
    mat[:,0:12]=mat[:,12:13]
    mat[:205,909:]=0;mat[410:,909:]=0
    tex('lettering',mat,dict(files=[cameras[i-1]['name']for i in [292,293]],plane=p))
    silhouette('coat',269,[533,265,538,251,549,245,562,244,593,236,624,234,642,242,655,247,671,258,695,274,693,284,681,295,671,297,651,284,622,280,612,274,573,268,544,277])
    silhouette('bag',68,[36,136,47,114,61,106,65,91,99,81,120,88,131,105,154,118,173,165,183,184,188,214,209,225,182,232,174,248,117,257,69,254,45,245,32,247,43,222])
    silhouette('tape',269,[578,342,587,338,602,340,600,345,594,346,592,350,579,348])
    silhouette('cup',292,[716,529,739,516,754,517,762,523,761,530,775,531,777,539,762,553,756,561,734,559])
    cv.imwrite(str(W/'proof/letters.jpg'),cv.resize(mat,(640,295)))
    cv.imwrite(str(W/'proof/desktop.jpg'),texdata['surface'][:,:,::-1])
    cv.imwrite(str(W/'proof/dell.jpg'),texdata['dell'][:,:,::-1])
def room():
    # UR Base Z-up. Planes measured from ARKit depth, with fitted floor in the stand model.
    q(plane(F,-3.81,1.05,-8.65,.96),[250,249,245],'carpet',[[0,0],[4.4,0],[4.4,8.7],[0,8.7]])
    def wall(poly,top,bot):
        q(poly,[top,top,bot,bot])
    wall(alongx(-3.804,-8.65,.955,2.14,F),[247,244,232],[178,177,170])
    wall(alongx(1.044,-8.65,.955,2.14,F),[244,240,229],[185,183,175])
    wall(alongy(-8.63,1.044,-3.804,2.14,F),[215,210,198],[171,171,165])
    wall(alongy(.948,1.044,-3.804,2.14,F),[232,229,221],[182,183,173])
    q(plane(2.138,-3.81,1.05,-8.7,.98),201,'ceiling',[[0,0],[1.8,0],[1.8,7.6],[0,7.6]])
    for z in [F+.04,.08]:
        box([-1.38,.938,z],[4.84,.022,.042],115)
    box([-1.37,-8.57,.70],[2.99,.052,2.05],38)
    q(alongy(-8.54,.085,-2.83,1.675,-.257),226,'screen')
    box([.105,-2.56,.058],[1.50,.057,1.81],[128,126,122])
    q(alongy(-2.528,.85,-.639,.958,-.836),[192,193,198],'partition')
    for x in [-.46,.67]:
        box([x,-2.51,F+.008],[.072,.42,.015],190)
        box([x,-2.52,F+.088],[.072,.013,.162],152)
        for z in [-.715,-.776]:tube([x,-2.505,z],[x,-2.51,z],.0075,211,8)
    shadow(.1,-2.55,1.2,.135,.65)
    tube([.83,-2.01,F],[.83,-2.01,2.135],.168,239,64)
    tube([.83,-2.01,F],[.83,-2.01,F+.025],.29,234,56)
    shadow(.83,-2.01,.36,.33,.64)
    for i in range(20):
        x=-3.78+i*.24
        shadow(x,.94,.33,.15,.25)
        shadow(-3.8,.93-.48*i,.18,.57,.45)
        shadow(1.04,.93-.48*i,.18,.57,.45)
def signage():
    # Three image regions from the same registered sign.
    box([-3.739,-.641,.255],[.073,1.90,1.21],[63,43,78])
    for j in range(17):
        for k in range(29):
            y=-1.569+k*.065+.032*(j%2);z=-.34+j*.074
            if (z>.73 or z<-.17) and (y<-.95 or y>-.01):continue
            if -1.55<y<-.26 and -.15<z<.71:continue
            tube([-3.703,y,z],[-3.689,y,z],.031,[134,98,165],10)
            tube([-3.688,y,z],[-3.687,y,z],.023,[41,25,48],10)
    for x0,x1,y0,y1 in [(0,892,0,548),(892,1248,219,401)]:
        a=x0/1280;b=x1/1280;c=y0/590;d=y1/590
        ya=-1.554+1.84*a;yb=-1.554+1.84*b
        t=.706-.853*c;bt=.706-.853*d
        box([-3.654,(ya+yb)/2,(t+bt)/2],[.058,yb-ya,t-bt],[184,65,37])
        q(alongx(-3.623,ya,yb,t,bt),220,'lettering',[[a,c],[b,c],[b,d],[a,d]])
    box([-3.766,-1.95,.19],[.03,.60,.71],54)
    q(alongx(-3.749,-2.24,-1.66,.541,-.15),210,'award')
def monitor():
    # Back of the Dell housing, measured from the scan. Separate lip and bracket.
    box([-.431,-1.204,.052],[.498,.031,.298],[31,30,31])
    q(alongy(-1.1875,-.183,-.68,.203,.061),165,'dell')
    box([-.43,-1.202,.202],[.493,.03,.004],95)
    box([-.43,-1.172,.028],[.112,.033,.089],22)
    tube([-.43,-1.155,.026],[-.655,-1.152,.105],.019,[40,40,41],18)
    tube([-.655,-1.152,-.23],[-.655,-1.152,.11],.021,42,18)
    tube([-.655,-1.152,.087],[-.655,-1.152,.111],.023,70,20)
    box([-.653,-1.151,.111],[.019,.022,.003],[64,153,158])
    for y in [-.33,-.80]:
        box([-.847,y,-.378],[.021,.535,.76],40)
    box([-.84,-.583,.037],[.022,.925,.066],55)
    box([-.337,-1.153,-.36],[1.005,.017,.722],44)
    box([-.846,-.651,.062],[.022,.49,.271],36)
    box([-.832,-.648,.063],[.012,.471,.25],[27,29,30])
    q(alongx(-.825,-.876,-.42,.176,-.05),[[31,35,38],[43,47,51],[24,27,30],[17,20,23]])
    box([-.831,-.65,.197],[.028,.493,.003],72)
    for i in range(14):
        tube([-.816,-.642+.012*i,.039],[-.816,-.637+.012*i,.039],.0014,60,6)
    for y in [-.79,-.56]:
        tube([-.825,y,.035],[-.794,y,-.102],.004,27)
        tube([-.794,y,-.102],[-.847,y,-.382],.005,24)

def desk(xa,xb,ya,yb,z=-.11):
    x,y=(xa+xb)/2,(ya+yb)/2
    box([x,y,z-.015],[xb-xa,yb-ya,.03],[211,207,197])
    q(plane(z+.0006,xa,xb,ya,yb),[218,215,210],'surface')
    for xx in (xa+.041,xb-.041):
        for yy in (ya+.041,yb-.041):
            tube([xx,yy,F],[xx,yy,z-.036],.021,[221,215,204],14)
            tube([xx,yy,z-.052],[xx,yy,z-.03],.035,170,10)
            tube([xx,yy,F],[xx,yy,F+.013],.022,45,10)
            shadow(xx,yy,.066,.059,.67)
    shadow(x,y,(xb-xa)*.74,(yb-ya)*1.25,.46)
def chair(x,y,angle):
    # Curved backrest and cushion. In local coordinates the back is at negative Y.
    a=math.radians(angle)
    rot=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    def f(i,j,k):return np.array([x,y,k])+rot@np.array([i,j,0.])
    shadow(x,y,.435,.399,.53)
    tube(f(0,0,F+.062),f(0,0,-.413),.035,48)
    tube(f(0,0,F+.165),f(0,0,-.413),.024,120)
    for i in range(5):
        d,e=np.sin(1.25663*i)*.296,np.cos(1.25663*i)*.296
        tube(f(0,0,F+.14),f(d,e,F+.058),.018,110,8,.014)
        tube(f(d-.019,e,F+.031),f(d+.019,e,F+.031),.031,34,10)
        shadow(f(d,e,0)[0],f(d,e,0)[1],.05,.05,.6)
    for s in (-1,1):
        tube(f(.197*s,-.2,-.424),f(.213*s,-.252,-.015),.013,38,10)
        tube(f(.226*s,-.125,-.412),f(.247*s,-.086,-.191),.014,129,10)
        tube(f(.247*s,-.175,-.192),f(.247*s,.119,-.192),.018,55,10)
        tube(f(.247*s,-.09,-.205),f(.247*s,.091,-.205),.013,93,9)
    for i in range(12):
        def back(t,z):return f(.217*t,-.265+.05*t*t-.124*z,z)
        a=i/6-1;b=(i+1)/6-1
        z=.108-.023*a*a;t=.108-.023*b*b
        q([back(a,z),back(b,t),back(b,-.313),back(a,-.313)],175,'fabric',[[i/12,0],[(i+1)/12,0],[(i+1)/12,1],[i/12,1]])
        tube(back(a,z),back(b,t),.011,39,7)
        tube(back(a,-.313),back(b,-.313),.014,42,7)
    for z,r,h in [(-.397,1.,.04),(-.439,.96,-.03)]:
        def edge(j):
            u,v=np.cos(j*.19635),np.sin(j*.19635)
            return f(np.sign(u)*abs(u)**.46*.222*r,np.sign(v)*abs(v)**.46*.223*r,z)
        for i in range(32):
            a,b=edge(i),edge(i+1);p=f(0,0,z+h)
            q([a,b,p,p],[[46,43,43],[45,44,45],[55,52,54],[55,52,54]] if h>0 else 31)
            if h>0:q([a,b,b-[0,0,.048],a-[0,0,.048]],38)
def furniture():
    desk(-2.66,-1.653,-2.083,-1.482)
    desk(-3.707,-2.68,-2.122,-1.53)
    desk(-3.712,-1.593,-.87,-.264)
    for i in range(4):
        y=-2.695-1.10*i
        desk(-3.76,-1.79,y-.669,y)
        if i>0:desk(-.39,.99,y-.648,y)
        for j,x in enumerate([-2.235,-3.15]):
            if i==0:chair(x+.048,y+.268,180-12*j)
            if not (j==1 and i==1):chair(x+.06*i,y-.896,(-1)**j*(12+i*4))
    for args in [(-2.27,-1.118,-118),(-3.32,-1.193,-158),(-1.9,-.08,164),(-2.94,-.039,177),(-.31,-3.51,96),(-1.01,-4.756,92)]:chair(*args)
    # Backpacks and clothing from the scan. Separate support planes for the two depths.
    q(alongx(-1.463,-2.069,-1.713,-.412,F+.01),216,'bag')
    shadow(-1.463,-1.886,.235,.254,.7)
    q(alongy(-3.706,-2.19,-3.164,.145,-.159),225,'coat')
    box([-2.642,-3.867,-.053],[.79,.235,.096],[201,158,22])
    q(alongx(-2.185,-4.105,-3.785,.028,-.118),200,'coat')
    for xx in [-2.119,-3.16]:
        box([xx,-4.24,-.047],[.32,.236,.13],[37,40,47])
    tube([-1.959,-2.829,-.11],[-1.959,-2.829,-.062],.043,[226,171,24])
    tube([-1.959,-2.829,-.061],[-1.959,-2.829,-.06],.025,47)
    # Notebook on the desk, oriented along the edge as in the scan.
    box([-2.142,-.537,-.10],[.336,.235,.016],162)
    q(plane(-.091,-2.3,-1.988,-.638,-.52),36)
    for row in range(5):
        for j in range(14):
            box([-2.286+j*.022,-.626+.021*row,-.089],[.019,.016,.005],66)
    box([-2.142,-.46,-.091],[.118,.071,.002],145)
    q([[-2.31,-.694,.124],[-1.974,-.694,.124],[-1.974,-.651,-.102],[-2.31,-.651,-.102]],43)
    q([[-2.302,-.694,.113],[-1.982,-.694,.113],[-1.982,-.654,-.091],[-2.302,-.654,-.091]],[[35,39,47],[41,45,58],[67,66,69],[44,46,57]])
    tube([-2.91,-.509,-.11],[-2.91,-.509,-.015],.038,239,24,.045)
    tube([-2.91,-.509,-.015],[-2.91,-.509,-.014],.04,99,24)
    box([-2.97,-.709,-.06],[.24,.117,.096],[109,178,210])
    q(alongx(-2.847,-.764,-.649,-.013,-.106),215,'deskbox')
    q(alongy(-.771,-3.087,-2.853,-.013,-.107),220,'deskbox')
    q(plane(-.009,-3.08,-2.85,-.764,-.651),231,'deskbox')
    for i in range(4):
        box([-1.855,-.723,-.101+.003*i],[.19,.093,.003],[219,215,198])
    box([-1.9,-.726,-.065],[.139,.083,.061],[43,102,84])
    q(plane(-.033,-1.968,-1.831,-.761,-.688),211,'green')
    for x in [-1.724,-1.746,-1.768]:
        tube([x,-.696,-.103],[x,-.634,-.103],.0068,[157,151,134],10)
    q(plane(-.109,-2.012,-1.702,-.51,-.359),232,'paper')
    # Wires and mouse
    for j in range(16):
        t=j/16;s=(j+1)/16
        tube([-1.978+.36*t,-.585+.128*np.sin(t*5),-.106],[-1.978+.36*s,-.585+.128*np.sin(s*5),-.106],.0024,39,6)
    box([-1.835,-.412,-.095],[.061,.093,.03],35)
    tube([-2.741,-.484,-.109],[-2.741,-.484,.072],.029,[141,174,197],16,.024)
    tube([-2.741,-.484,.073],[-2.741,-.484,.102],.013,[52,85,155])
    # Whiteboard and radiator on the +Y wall
    for j in range(63):
        x=-3.565+.070*j
        box([x,.849,-.489],[.039,.094,.445],[147,159,35])
        tube([x,.82,-.68],[x,.82,-.303],.017,[133,149,32],8)
    for z in [-.679,-.326]:tube([-3.711,.846,z],[.93,.846,z],.024,[158,167,38])
    box([-1.332,.794,.56],[4.19,.032,1.31],194)
    q(alongy(.774,-3.403,.74,1.202,-.079),[213,211,198])
    for z in [1.209,-.098]:box([-1.335,.745,z],[4.21,.06,.021],162)
    # Return wall and feet, behind the stand
    for x in [.68,-3.23]:
        box([x,.73,.011],[.035,.037,1.6],174)
        box([x,.716,-.789],[.055,.415,.046],150)
def save():
    for k in list(texdata):
        if k not in assets:del texdata[k];del log[k]
    texdata['ao']=np.uint8(255*np.clip(shade,0,1))
    v={k:np.float32(np.vstack(g))for k,g in assets.items()}
    np.savez(W/'data/room.npz',**texdata,**{'mesh_'+k:a for k,a in v.items()})
    print('triangles',sum(len(x)//3 for x in v.values()),list(v),flush=True)
    (W/'reports/inputs.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':
    setup();room();signage();monitor();furniture();save()
