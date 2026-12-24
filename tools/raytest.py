from sorbonne import *
from sorbonne.model import *

cfg = Config(engine="isaac", quality="rtx-single", chess=True)
with Env(cfg) as e:
    o, i = e.reset()
    print("first", i["timings_s"], [(k, v.shape, v.mean()) for k, v in e.render(raw=True).items()])
    print(e.renderer.device.kit.call("gfx_diagnostic", str(RESULT / "blackout-isolated")))
    o, r, t, l, i = e.step()
    print("state", i["solver_time"], len(i["contacts"]))
    assert len(i["contacts"]) > 0
