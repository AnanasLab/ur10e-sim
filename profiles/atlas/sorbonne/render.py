"""Sensor readout is independent from simulation. Read buffers are immutable per frame."""

from .model import *
from time import perf_counter as clock
import cv2 as cv
import importlib.util


def _camera_response():
    # Keep the original module relative to its calibration files without shadowing user imports.
    name = "sorbonne_atlas_response"
    spec = importlib.util.spec_from_file_location(name, ART / "response.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CameraResponse


CameraResponse = _camera_response()


class Ray:
    def __init__(self, cfg, quality, led):
        from .kit import Kit

        # A second Kit process is necessary: opening a render context detaches
        # the current PhysX stage in Kit 6.2. Never attach a physics scene here.
        # Enforce zero pipeline depth even with multiple accumulation passes.
        # Extra draws alone do not guarantee that each side camera has the current objects.
        self.kit = Kit(cfg, render=True, low_latency=True)
        self.quality = quality
        self.led = led
        self.specs = None
        self.calibration = None

    def reset(self, specs):
        key = [
            (k, o["kind"], o["size"], o.get("color"), o.get("symbol"), o.get("raised"))
            for k, o in specs.items()
        ]
        if self.specs != key:
            self.kit.call("visual", specs, self.quality, self.led)
            if self.calibration is not None:
                self.kit.call("gfx_calibration", self.calibration)
            self.specs = key

    def capture(self, links, cams, objects):
        return self.kit.call("gfx_capture", links, cams, objects)

    def close(self):
        self.kit.close()


class Renderer:
    def __init__(self, env):
        self.cfg = env.cfg
        self.quality = q = env.quality
        if q.startswith("rtx"):
            cls = Ray
        elif q.startswith("cycles"):
            from .cycles import Cycles as cls
        elif q.startswith("mj"):
            if self.cfg.engine != "mujoco":
                raise ValueError("mj modes use the native MuJoCo renderer")
            from .native import Native as cls
        else:
            from .gl import Raster as cls
        self.responses = {k: CameraResponse(k) for k in self.cfg.cameras}
        suffix = "-on" if env.led else "-off"
        calibrated = ART / "response" / (q + suffix + ".json")
        if q == "rtx-still" and not calibrated.exists():
            calibrated = ART / "response" / ("rtx" + suffix + ".json")
        if calibrated.exists():
            table = read(calibrated)
            for k, fn in self.responses.items():
                fn.lut = np.ascontiguousarray(table[k], np.uint8)
        finish = ART / "optics" / (q + suffix + ".json")
        if finish.is_file():
            from .optics import Response

            data = read(finish)
            self.responses = {
                k: Response(fn, data[k]) if data.get(k) else fn for k, fn in self.responses.items()
            }
        self.device = cls(env.cfg, env.quality, env.led)
        if q in CUDA_MODES:
            self.device.calibration = {}
            for k, fn in self.responses.items():
                w, h = RIG[k]["size"]
                xy = fn.xy if fn.xy.size else np.indices((h, w), "f")[::-1].transpose(1, 2, 0)
                self.device.calibration[k] = (xy, fn.lut, getattr(fn, "p", np.zeros(12, "f")))

    def reset(self, specs):
        self.device.reset(specs)

    def pinholes(self):
        frames, _ = self.device.kit.call("gfx_pinholes")
        return {k: x[:, :, :3] for k, x in frames.items()}

    def capture(self, links, cams, objects):
        start = clock()
        pixels, times = self.device.capture(links, cams, objects)
        mid = clock()
        if self.quality in CUDA_MODES:
            # Device processing lies inside capture(). Count each part only once.
            times["acquire"] = max(0.0, mid - start - times["rgb"])
            return None, pixels, times
        rgb = {}
        raw = {}
        self.native = {}
        for k, img in pixels.items():
            self.native[k] = img[:, :, :3]
            self.native[k].flags.writeable = False
            w, h = RIG[k]["size"]
            if img.shape[:2] != (h, w):
                img = cv.resize(img, (w, h), interpolation=cv.INTER_LINEAR)
            raw[k] = img[:, :, :3]
            rgb[k] = self.responses[k](img, None)
        times["rgb"] = clock() - mid
        times["acquire"] = mid - start
        return raw, rgb, times

    def close(self):
        self.device.close()
