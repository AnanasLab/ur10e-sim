"""One-off depth and color bake, using the existing offline gsplat image."""
from pathlib import Path
import json,numpy as np,torch,cv2 as cv
from gsplat import rasterization
root=Path('/archive'); out=Path('/out')
torch.set_num_threads(4)
old=torch.load(root/'splat_urbase/checkpoint.pt',map_location='cpu',weights_only=True)['splats']
new=torch.load(root/'difix_holdout_20261209/splat_distill/checkpoint.pt',map_location='cpu',weights_only=True)['splats']
for k in ('means','quats','opacities','scales'):assert torch.equal(old[k],new[k]),k
xyz=old['means'].numpy()
# Recover the exact point subset from the ordered PLY/field. Exact float32 triples.
v=np.load(out/'xyz.npy')
def keys(x):return np.ascontiguousarray(x,dtype='f').view('V12').ravel()
# direct sequential membership by hash of XYZ (handles the rare duplicate)
tab={tuple(x):j for j,x in enumerate(v)}
idx=np.full(len(v),-1,np.int32)
room=np.flatnonzero(np.load('/room.npy'))
for a in room:
 j=tab.get(tuple(xyz[a]))
 if j is not None:idx[j]=a
if (idx<0).any():
 print('index fallback',np.sum(idx<0),flush=True)
 from scipy.spatial import cKDTree
 d,idx=cKDTree(xyz[room]).query(v)
 assert d.max()<1e-5,d.max()
 idx=room[idx]
assert np.max(abs(xyz[idx]-v))<.00001
np.save(out/'ids.npy',idx)
for k,s in [('raw',old),('difix',new)]:
 sh=torch.cat((s['sh0'][idx],s['shN'][idx]),1).numpy().astype('f')
 np.save(out/(k+'_sh.npy'),sh)
print(len(idx),'aligned',flush=True)
views=json.loads((out/'views.json').read_text())
scene=old
center=np.array(views['cube0']['T'])[:3,3]
mask=(v[:,2]>-.847+.082)&(v[:,0]<1.044-.082)&(v[:,1]<.948-.082)
distance=np.linalg.norm(v-center,axis=1)
np.save(out/'radius.npy',distance)
def gpu(x):return torch.as_tensor(np.asarray(x),dtype=torch.float32,device='cuda')
def build(mask):
 ids=idx[mask]
 return [t[ids].contiguous().cuda() for t in (scene['means'],scene['quats'],scene['scales'].exp(),scene['opacities'].sigmoid().reshape(-1),torch.cat((scene['sh0'],scene['shN']),1))]
for cube in [False,True]:
 args=build(mask & ((distance>=1.55) if cube else True))
 print('cloud',cube,len(args[0]),flush=True)
 for name,q in views.items():
    if name.startswith('cube')!=cube:continue
    view=gpu(np.linalg.inv(q['T']))[None];K=gpu(q['K'])[None]
    col,alpha,_=rasterization(*args,view,K,*q['size'],render_mode='RGB+ED',sh_degree=3,packed=False,with_ut=True,with_eval3d=True)
    data=col[0].cpu().numpy();a=alpha[0,:,:,0].cpu().numpy()
    z=np.clip(np.nan_to_num(data[:,:,3]),0,30).astype('f')
    z=cv.medianBlur(z,5)
    np.save(out/(name+'_z.npy'),np.dstack((z,a)).astype('float16'))
    if cube or name in ('left','right','a21'):
        val=np.dstack((data[:,:,:3],a));np.save(out/(name+'_color.npy'),np.uint8(np.clip(val*255+.5,0,255)))
 print('baked',cube,flush=True)

