from sorbonne import *
from sorbonne.model import *
from sorbonne.render import Ray
import sys, os

probe = os.environ.get("SORBONNE_DELAY_PROBE", "")
os.environ["SORBONNE_DELAY_PROBE"] = probe
for mode in sys.argv[1:] or ["rtx-low"]:
    cfg = Config(engine="isaac", chess=True, quality=mode)
    ray = Ray(cfg, cfg.quality, False)
    try:
        ray.reset(objects(cfg, {}))
        print(mode, ray.kit.log)
        for tag, ms, err in ray.kit.call("gfx_latency", str(RESULT / "latency" / probe / mode)):
            print(tag, ms, err)
    finally:
        ray.close()
