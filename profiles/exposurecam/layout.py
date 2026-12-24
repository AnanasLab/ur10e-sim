from scout import *
def depth(i):return np.load(G/'depth'/(Path(cameras[i-1]['name']).stem+'.npy'))
def rays(i,pts):
    ij=np.asarray(pts).reshape(-1,2)
    return (np.c_[ij,np.ones(len(ij))]@np.linalg.inv(K[i-1]).T)@T[i-1,:3,:3].T
def at(i,pts,d=2,v=-.847):
    p=T[i-1,:3,3]
    r=rays(i,(np.array(pts)+.5)*2.4-.5)
    return p+r*((v-p[d])/r[:,d])[:,None]
def locate(i,pts):
    q=np.array(pts).reshape(-1,2)
    xy=np.int32(q*.32)
    ds=depth(i)
    z=[np.nanmedian(ds[max(0,y-1):y+2,max(0,x-1):x+2])for x,y in xy]
    return T[i-1,:3,3]+rays(i,(q+.5)*2.4-.5)*np.array(z)[:,None]
def thumb(i):
    x=cv.resize(img(i),(800,600),interpolation=cv.INTER_AREA)
    cv.imwrite(str(W/'proof'/f's{i}.jpg'),x,[cv.IMWRITE_JPEG_QUALITY,92])
if __name__=='__main__':
    for i in [19,28,64,208,240,244,266,267,268,269,270,271,272,273,274,275,276,277,278,285,288,289,290,291,292,293,294,338,341,345,347,442]:
        thumb(i)
    for i in [269,270,271,273,275,291,268,244,338,345]:
        a=depth(i);q=np.stack(np.meshgrid(np.arange(256),np.arange(192)),axis=2).reshape(-1,2)
        pts=T[i-1,:3,3]+rays(i,(q+.5)*7.5-.5)*a.reshape(-1,1)
        def peaks(col):
            ns,b=np.histogram(col,bins=np.arange(-6,3,.04));ids=ns.argsort()[::-1][:3]
            return ' '.join(f'{b[j]+.02:.2f}({ns[j]})'for j in ids)
        print(i,peaks(pts[:,0]),peaks(pts[:,1]),peaks(pts[:,2]))

