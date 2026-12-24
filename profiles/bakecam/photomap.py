"""Calibrated extension of the shoulder background to the right of Dell.
Training poses only. Build an unlit layer as a single wide pinhole projection.
"""
from replay import *
from hybrid import matref
from scene6 import Reference
cv.setNumThreads(3)
T=np.load(data/'shoulder_down_T.npy')
# Shoulder sweeps are close to pure rotation. Use an intermediate camera near +5 deg.
pivot=T[15100]
def matrix(t):
    return np.array([[1.,0.,1536],[0.,1.,416],[0.,0.,1.]])@matref(t)
def project(a,i):
    M=matrix(pivot)@np.linalg.inv(matref(T[i]))
    if i!=13230:return cv.warpPerspective(a,M,(4992,2048),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    # Ease the edge of the measured field of view where there is no image above it.
    xy=np.indices((2048,4992),dtype='f')[::-1].transpose(1,2,0)
    uv=cv.perspectiveTransform(np.ascontiguousarray(xy),np.linalg.inv(M))
    uv[:,:,1]+=np.clip(1.-uv[:,:,1]/270.,0,1.3)*48
    uv[:,:,0]-=np.clip((uv[:,:,0]-1700.)/220.,0,1.3)*23
    return cv.remap(a,uv,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
def merge(bg,img,alpha):
    return cv.blendLinear(img,bg,alpha,1-alpha)
def run():
    ref=Reference('shoulder_down')
    src=[ref.read(i) for i in [0,1216,13230]]
    ref.close()
    l,m,r=src
    x=np.arange(1920)
    # First frame has two fingers in a uniformly grey patch on the far partition.
    # Fit the missing strip using the measured colors either side.
    mix=np.linspace(0,1,166,dtype='f')[None,:,None]
    l[:181,775:941]=np.uint8(l[:181,774:775]*(1-mix)+l[:181,941:942]*mix+.5)
    y=np.int32(365+.0305*x)
    for i in range(1080):
        use=i>y;l[i,use]=l[y[use],x[use]]
    # Remove the two small slivers of real aluminium at the outer edges.
    for j in range(384):
        a=int(81+.36*j)
        l[j,:a]=l[j,a+10]
        b=int(1813-.27*j)
        l[j,b:]=l[j,b-4]
    bg=project(l,0)
    def weight(i,start,slant,end):
        a=x[None,:]-np.arange(1080)[:,None]*slant
        return project(np.clip((a-start)/(end-start),0,1).astype('f'),i)
    # Sample to the right of all arms and cables in each source.
    # The moving wrist and every object on the table are redrawn from live geometry.
    a=weight(1216,1460,-.10,1510)
    bg=merge(bg,project(m,1216),a)
    b=weight(13230,1248,.043,1302)
    bg=merge(bg,project(r,13230),b)
    np.save(data/'photo.npy',bg)
    np.save(data/'photo_matrix.npy',matrix(pivot))
    thumb('photomap',bg)
    for i in [24060,24078,24088,24120,15195]:
        p=ROOT/f'runs/check/shoulder_down-{i}-'
        if not Path(str(p)+'bare.npy').exists():continue
        f=np.load(str(p)+'bare.npy');mk=np.load(str(p)+'mask.npy')
        g=cv.warpPerspective(bg,matref(T[i])@np.linalg.inv(matrix(pivot)),(1920,1080),borderMode=cv.BORDER_REPLICATE)
        g[mk>0]=f[mk>0]
        thumb('p'+str(i),g)
        save(ROOT/'proof'/f'photo{i}.jpg',g)
if __name__=='__main__':run()
