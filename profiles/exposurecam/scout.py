import os,json,numpy as np,cv2 as cv
from pathlib import Path
G,R,Z,W=[Path(os.environ[k])for k in 'GRZW']
cameras=json.loads((G/'cameras.json').read_text())['frames']
V=np.array([c['world_to_camera'] for c in cameras]); K=np.array([c['intrinsics'] for c in cameras]); T=np.linalg.inv(V)
def img(i):return cv.imread(str(G/cameras[i-1]['name']))
def grid(name,ids,n=5,w=220):
    h=w*3//4
    a=np.zeros((h*((len(ids)+n-1)//n),w*n,3),'u1')
    for j,i in enumerate(ids):
        x=cv.resize(img(i),(w,h),interpolation=cv.INTER_AREA)
        cv.putText(x,str(i),(3,16),cv.FONT_HERSHEY_DUPLEX,.56,(0,0,0),3)
        cv.putText(x,str(i),(3,16),cv.FONT_HERSHEY_DUPLEX,.56,(60,245,245),1)
        u=j%n*w;v=j//n*h;a[v:v+h,u:u+w]=x
    cv.imwrite(str(W/'proof'/f'{name}.jpg'),a,[cv.IMWRITE_JPEG_QUALITY,88])
if __name__=='__main__':
    d=np.load(G/'depth/00001.npy')
    print(d.shape,d.dtype,np.nanpercentile(d,[5,50,95]),os.listdir(G/'confidence')[:2])
    print(len(T),T[:,:3,3].min(0),T[:,:3,3].max(0))
    print(json.loads((G/'frameset.json').read_text())['frames'][0].keys())
    for k in ['scan','free']:
        r=json.loads((Z/'reports'/(k+'.json')).read_text())
        for j in [0,28,44,74]:
            q=np.array(r[j]['T']);cost=np.linalg.norm(T[:,:3,3]-q[:3,3],axis=1)+1.4*(1-T[:,:3,2]@q[:3,2])
            ind=cost.argsort()[:4];print(k,j,ind+1,np.round(T[ind[0],:3,3],2),round(float(T[ind[0],:3,2]@q[:3,2]),2))
    grid('all',range(1,len(T)+1,9),8,169)

