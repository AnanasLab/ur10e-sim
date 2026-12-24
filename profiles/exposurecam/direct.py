"""Only RGB and measured depth from registered scan views. No furniture assets."""
from layout import *
import relight
from scipy.ndimage import distance_transform_edt
cv.setNumThreads(3)
data={};log={}
def patch(name,i,outline,low=.3,high=10,blur=4,fade=4,exposure=.81):
    photo=img(i)
    p=np.asarray(outline,'f').reshape(-1,2)
    region=np.zeros(photo.shape[:2],'u1')
    cv.fillPoly(region,[np.int32((p+.5)*2.4)],255)
    region=cv.erode(region,np.ones((3,3),'u1'))
    a=cv.distanceTransform(region,cv.DIST_L2,3)
    alpha=np.uint8(np.clip(a*255/(2.4*fade),0,255))
    relight.apply(i,photo,region,exposure)
    photo[alpha==0]=0
    z=depth(i).astype('f')
    valid=cv.resize(region,(z.shape[1],z.shape[0]),interpolation=cv.INTER_NEAREST)>0
    valid&=np.isfinite(z)&(z>low)&(z<high)
    assert valid.sum()>10,name
    # Fill unreliable returns only from the same crop. Thin desk legs have fewer
    # pixels than the depth sensor. Regularize inverse depth within each view.
    ii=distance_transform_edt(~valid,return_distances=False,return_indices=True)
    inv=1./z[tuple(ii)]
    smooth=cv.GaussianBlur(inv,(0,0),blur)
    # Regularize thin objects with a robust local inverse-depth fit.
    if name in ('panel','wall','wallfoot','far','rear','desk','chair','board','logo','logotop'):
        rows,cols=np.indices(z.shape)
        M=np.stack((cols,rows,np.ones_like(rows)),axis=-1).astype(float)
        A=M[valid]; b=inv[valid]
        w=np.ones_like(b)
        for _ in range(5):
            beta=np.linalg.lstsq(A*w[:,None],b*w,rcond=None)[0]
            w=(.00025+(A@beta-b)**2)**-.25
        fit=np.clip(M@beta,*np.percentile(b,[1,99]))
        factor=.90 if name in ('far','rear','chair','desk') else .99
        smooth=smooth*(1-factor)+fit*factor
    z=1./smooth
    r,c=z.shape
    y,x=np.indices((r,c))
    pix=np.stack([(x.ravel()+.5)*7.5-.5,(y.ravel()+.5)*7.5-.5],axis=1)
    xyz=T[i-1,:3,3]+rays(i,pix)*z.reshape(-1,1)
    # Homogeneous UV preserves the calibrated source projection.
    coord=np.c_[(pix+.5)/np.array([1920,1440]),np.ones(len(pix))]*z.reshape(-1,1)
    idx=np.arange(r*c).reshape(r,c)[:-1,:-1].ravel()
    tri=np.vstack([idx,idx+1,idx+c,idx+c,idx+1,idx+c+1]).T.reshape(-1,3)
    keep=cv.resize(cv.dilate(region,np.ones((17,17),'u1')),(c,r)).ravel()
    tri=tri[keep[tri].max(axis=1)>0]
    x,y,w,h=cv.boundingRect(region)
    u=coord[:,0];v=coord[:,1]
    u[:]=(u*1920-x*coord[:,2])/w;v[:]=(v*1440-y*coord[:,2])/h
    data['mesh_'+name]=np.float32(np.c_[xyz,coord,np.full(len(xyz),exposure)][tri].reshape(-1,7))
    data[name]=np.ascontiguousarray(np.dstack((photo[:,:,::-1],alpha))[y:y+h,x:x+w])
    log[name]=dict(source=cameras[i-1]['name'],polygon_800=p.tolist(),numDepth=int(valid.sum()),triangles=len(tri),blur=blur,depth_range_m=[low,high],fade=fade,gain=exposure)
def main():
    # Ignore every occupied area and all parts of the robot and its cage.
    patch('floorwall',451,[452,0,798,0,799,599,230,599,416,276,443,99],.5,3.8,2,15,.83)
    patch('carpet',73,[0,0,191,0,217,36,323,599,0,599],.6,3,1,12,.74)
    patch('carpetnear',442,[101,3,225,0,266,55,348,70,364,167,335,220,372,346,502,374,507,556,367,590,280,318,151,324],.55,3,1,7,.61)
    patch('underdesk',64,[123,212,137,218,156,276,173,283,187,269,166,208,184,199,310,218,305,298,331,386,360,597,0,599,0,379,137,342,197,319,197,290,153,279],.5,3.1,2.1,7,.73)
    patch('floorclose',68,[0,268,129,266,233,248,241,209,309,207,310,598,1,599],.4,3.8,2,9,.73)
    patch('floor',208,[214,134,286,72,434,118,503,114,562,40,734,63,789,107,779,258,654,302,601,512,408,593,322,572,287,282],.5,2.4,1.3,12,.69)
    patch('aisle',448,[262,163,370,229,521,234,585,295,536,483,437,590,320,594,317,284],.55,3,2,12,.67)
    patch('far',268,[435,2,797,2,799,234,730,238,663,318,661,428,601,525,578,590,399,596,404,479,471,451,493,281,464,232,491,155,441,94],1.6,10,7,9,.78)
    patch('rear',269,[506,35,799,25,799,389,604,422,597,514,504,535,350,582,365,442,457,388,488,316],1.7,7,7,9,.81)
    patch('wall',379,[256,178,470,183,466,443,265,470],1.5,4,2,2,.63)
    patch('wallfoot',278,[85,103,224,103,225,131,271,132,286,219,251,238,261,274,286,273,295,536,120,497,97,262],1.1,2.5,2,6,.64)
    patch('partition',278,[412,113,465,112,447,566,354,546,357,304,408,261,383,193],1.1,2.5,2,8,.64)
    patch('board',291,[389,338,475,339,479,441,393,443],2.7,4.4,2,3,.78)
    patch('logo',292,[441,364,617,364,672,314,673,365,777,367,777,426,677,427,676,467,544,462,440,460],2.6,4.6,4,2,.77)
    patch('logotop',293,[115,366,321,352,326,393,116,404],2.5,4.5,4,1,.77)
    patch('desk',270,[388,2,689,2,685,252,798,284,797,533,785,598,233,599,237,405,330,378,391,348,408,276,406,228,407,143],1.01,4.55,9,6,.83)
    patch('chair',272,[620,328,708,340,750,350,734,524,719,595,462,598,470,545,548,464,600,399],1.10,3.8,7,5,.86)
    patch('bag',68,[36,136,47,114,61,106,65,91,99,81,120,88,131,105,154,118,173,165,183,184,188,214,209,225,182,232,174,248,117,257,69,254,45,245,32,247,43,222],.65,2.6,6,2,.79)
    patch('panel',324,[309,77,538,67,536,133,317,140],.65,2.15,5,1.4,.74)
    patch('column',266,[209,3,443,3,446,214,458,344,368,384,294,472,229,416,220,385,221,291],.84,3.0,6,14,.80)
    patch('radiator',19,[160,0,411,0,411,116,338,126,287,221,187,228,190,154,163,121],.94,4.4,4,4,.85)
    patch('sidetable',19,[167,249,319,245,343,374,350,582,180,589,102,547,133,503,169,481,197,378],1.0,3.5,4,7,.78)
    patch('sidefloor',442,[362,375,470,378,553,425,636,358,784,397,787,546,577,556,487,592,372,591],.5,3.5,1.3,9,.62)
    relight.proof()
    (W/'reports/transfer.json').write_text(json.dumps(dict(masks=relight.regions,layers=relight.layers),indent=2))
    np.savez(W/'data/direct.npz',**data)
    (W/'reports/direct.json').write_text(json.dumps(log,indent=2))
    print(sum(x['triangles']for x in log.values()),'triangles',flush=True)
    grid=np.full((((len(log)+3)//4)*181,4*242,3),112,'u1')
    for j,k in enumerate(log):
        a=data[k];h,w=a.shape[:2];s=min(235/w,173/h)
        b=cv.resize(a[:,:,:3][:,:,::-1],(int(w*s),int(h*s)),interpolation=cv.INTER_AREA)
        x=j%4*242;y=j//4*181
        grid[y:y+b.shape[0],x:x+b.shape[1]]=b
    cv.imwrite(str(W/'proof/direct.jpg'),grid)
if __name__=='__main__':main()
