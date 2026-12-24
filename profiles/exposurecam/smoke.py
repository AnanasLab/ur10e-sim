from sorbonne import Config, Env
cfg=Config(engine='isaac',quality='rtx-speed',chess=True,led=False)
with Env(cfg) as e:
    ob,_=e.reset(seed=5)
    ob,*_=e.step()
    assert e.renderer.background_active
    print({k:v.shape for k,v in ob["rgb"].items()})
