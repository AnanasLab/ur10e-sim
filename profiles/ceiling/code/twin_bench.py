"""Interleaved synchronous full-frame benchmark. No remote I/O in a measured interval."""
from dataclasses import replace
from time import perf_counter_ns as clock
import sys,json
import cv2 as cv
import numpy as np
from sorbonne import Env,Q0
from sorbonne.model import RIG,ROOT
import replay as rp
cv.setNumThreads(1)
modes=['live','bare','mesh','hybrid']
orders=[[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]]
def quant(vals):
    return dict(n=len(vals),median=float(np.median(vals)),mean=float(np.mean(vals)),p95=float(np.percentile(vals,95)),fps=float(1000/np.mean(vals)) if np.mean(vals)>0 else None,in_budget=float(np.mean(np.asarray(vals)<=1000/15)))
def run():
    cfg=replace(rp.cfg,background='hybrid')
    label=sys.argv[1] if len(sys.argv)>1 else 'speed'
    dst=ROOT/'reports'/f'{label}.json'
    report=dict(size={k:RIG[k]['size'] for k in cfg.cameras},engine=cfg.engine,quality=cfg.quality,hz=cfg.hz,physics_hz=cfg.physics_hz,seed=7,warmup=12,blocks=[],summary={})
    trace=[rp.pose(i) for i in range(24053,24105)]
    tic=clock()
    with Env(cfg) as e:
        obs,_=e.reset(seed=7)
        r=e.renderer
        report['cold_ms']=(clock()-tic)*1.e-6
        print('loaded',report['cold_ms'],[(k,a.shape)for k,a in obs['rgb'].items()],flush=True)
        lights=r.device.kit.call('gfx_emitter_list')
        report['lights']=sum('Ceiling_fit_' in x[0] and x[4]>0 for x in lights)
        assert report['lights']==9
        assert set(trace[0][2])-{'rocker'}==set(e.specs)
        report['near_sha256']=json.load(open(ROOT/'data/manifest.json'))['sha256']
        report['gaussians']=r.stream.h.splat_count
        original=r.capture
        def measured(*args):
            nonlocal rgb_t
            tic=clock()
            out=original(*args)
            rgb_t=(clock()-tic)*1e-6
            return out
        r.capture=measured
        rgb_t=None
        for rep,order in enumerate(orders):
            for ix in order:
                name=modes[ix]
                if r.stream is not None:
                    r.stream.close()
                    r.stream=None
                r.color=None
                r.cfg=replace(cfg,background=name)
                r.bgmode=name
                r.device.kit.call('gfx_bake_context','live' if name=='live' else 'baked')
                e.reset(seed=7)
                for _ in range(12):r.capture(*trace[0])
                block=dict(rep=rep,mode=name,render=[],draw=[],composite=[],step=[],step_rgb=[],physics=[])
                for pos in trace:
                    _,img,times=r.capture(*pos)
                    block['render'].append(rgb_t)
                    block['draw'].append(times['render']*1e3)
                    block['composite'].append(times.get('background_finish',0)*1e3)
                if rep==0:
                    for k,v in img.items():
                        assert v.shape[:2]==tuple(report['size'][k][::-1]) and v.std()>5 and v.dtype==np.uint8
                        if name=='hybrid':
                            assert cv.imwrite(str(ROOT/'review'/('bench-'+k+'.jpg')),v[:,:,::-1])
                # Same small continuous sweep, full chess setup and all dynamics active.
                for i in range(44):
                    q=Q0+np.deg2rad([5,1,1.2,1.3,1.1,3])*np.sin(i*.14)
                    a=clock()
                    o,_,_,_,inf=e.step(dict(q=q))
                    b=clock()
                    assert o['frame_id']==i+1 and len(o['rgb'])==4
                    if i>=8:
                        block['step'].append((b-a)*1e-6)
                        block['step_rgb'].append(rgb_t)
                        block['physics'].append(inf['timings_s']['physics']*1e3)
                if r.stream is not None:block['redraws']=r.stream.h.redraws
                report['blocks'].append(block)
                report['summary'][name]={k:quant([v for bl in report['blocks'] if bl['mode']==name for v in bl[k]])for k in ['render','draw','composite','step','step_rgb','physics']}
                tmp=dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(report))
                tmp.replace(dst)
                print(rep,name,*(round(np.median(block[k]),2)for k in ['render','draw','composite','step','physics']),block.get('redraws',''),flush=True)
    print('finished',flush=True)
if __name__=='__main__':run()


