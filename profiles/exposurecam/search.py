"""Compare measured scene points across the original 500 camera views."""
from layout import *
from collections import Counter
cv.setNumThreads(2)
raw=G.parent/'frameset_raw'
full=json.loads((raw/'frameset.json').read_text())['frames']
reg={r['name']:i for i,r in enumerate(cameras,1)}
def views():
    # Use the actual refined poses where available, and anchor unregistered
    # ARKit frames to the closest registered timestamp for screening only.
    valid=np.array([i for i,c in enumerate(full) if c['name'] in reg])
    for j,c in enumerate(full):
        i=reg.get(c['name'])
        if i is not None:
            v=V[i-1]
        else:
            t=valid[np.argmin(abs(valid-j))]
            v=np.array(c['world_to_camera'])@np.linalg.inv(np.array(full[t]['world_to_camera']))@V[reg[full[t]['name']]-1]
        yield c,np.array(c['intrinsics']),v,i
areas={
  'desk':(270,[450,379,677,282,750,293,685,344,707,355,534,442]),
  'rear':(269,[530,324,790,296,788,320,660,329,639,346,554,351]),
  'wall':(270,[419,92,669,90,666,184,420,187]),
  'side':(269,[537,97,723,98,704,201,544,198]),
  'screen':(268,[482,85,627,77,621,186,482,190])
}
def surface(i,outline):
    m=np.zeros((600,800),'uint8')
    cv.fillPoly(m,[np.array(outline,dtype='i').reshape(-1,2)],1)
    y,x=np.nonzero(cv.erode(m,np.ones((7,7),'u1'))[::3,::3])
    xy=np.stack((x,y),axis=1)*3
    uv=(xy+.5)*2.4-.5
    dep=depth(i)
    ix,iy=np.int32((uv+.5)/7.5).T
    z=dep[iy,ix]
    xyz=T[i-1,:3,3]+rays(i,uv)*z[:,None]
    return np.c_[xyz,np.ones(len(xyz))][np.isfinite(z)&(z>.5)]
def score():
    pts={name:surface(*area) for name,area in areas.items()}
    tab={k:[] for k in pts}
    for c,K0,v,r in views():
        im=None;dep=None
        for k,world in pts.items():
            pos=world@v[:3].T;z=pos[:,2]
            uv=(pos@K0.T)[:,:2]/np.maximum(.001,z[:,None])
            ids=np.flatnonzero((z>.6)&(uv[:,0]>3)&(uv[:,0]<1916)&(uv[:,1]>3)&(uv[:,1]<1436))
            if len(ids)<.04*len(z):continue
            if dep is None:dep=np.load(raw/c['depth'])
            ix,iy=np.int32((uv[ids]+.5)/7.5).T
            observed=dep[iy,ix]
            ids=ids[abs(observed-z[ids])<(.12+.026*z[ids])]
            if len(ids)<.04*len(z):continue
            if im is None:im=cv.imread(str(raw/c['name']))
            ij=uv[ids].round().astype(int)
            vals=im[ij[:,1],ij[:,0]]
            tab[k].append(dict(source=c['name'],index=r,covered=round(len(ids)/len(z),4),white=round(float((vals.min(1)>=250).mean()),4),p=np.percentile(vals.mean(1),[5,50,95]).round(1).tolist(),samples=len(vals)))
    for k,a in tab.items():
        a.sort(key=lambda r:r['white']+.2*(1-r['covered']))
        print(k,len(a),' '.join(f"{r['source'][7:12]}/{r['index']} cov{r['covered']:.2f} white{r['white']:.3f} {r['p']}" for r in a[:5]),flush=True)
    (W/'reports/search.json').write_text(json.dumps(dict(total=len(full),registered=len(reg),areas=areas,results=tab),indent=2))
if __name__=='__main__':score()
