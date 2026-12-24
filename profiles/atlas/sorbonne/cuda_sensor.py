"""Kit-local Warp lens warp and camera response for selected native RTX modes."""

from .model import *
from time import perf_counter as clock
import warp as wp

wp.init()
device = "cuda:0"


@wp.func
def fetch(src: wp.array(dtype=wp.uint8), x: int, y: int, w: int, k: int):
    return float(src[4 * (y * w + x) + k])


@wp.func
def channel(src: wp.array(dtype=wp.uint8), x: float, y: float, w: int, h: int, k: int):
    i = int(x)
    j = int(y)
    i1 = wp.min(i + 1, w - 1)
    j1 = wp.min(j + 1, h - 1)
    a = x - float(i)
    b = y - float(j)
    top = (1.0 - a) * fetch(src, i, j, w, k) + a * fetch(src, i1, j, w, k)
    low = (1.0 - a) * fetch(src, i, j1, w, k) + a * fetch(src, i1, j1, w, k)
    return wp.clamp(int((1.0 - b) * top + b * low + 0.5), 0, 255)


@wp.kernel
def sensor(
    src: wp.array(dtype=wp.uint8),
    xy: wp.array(dtype=wp.float32),
    lut: wp.array(dtype=wp.float32),
    params: wp.array(dtype=wp.float32),
    w: int,
    h: int,
    out: wp.array(dtype=wp.uint8),
):
    n = wp.tid()
    j = n // w
    i = n - j * w
    x = xy[2 * n]
    y = xy[2 * n + 1]
    q = wp.vec3i(channel(src, x, y, w, h, 0), channel(src, x, y, w, h, 1), channel(src, x, y, w, h, 2))
    dx = float(i) - params[9]
    dy = float(j) - params[10]
    r2 = (dy * dy + dx * dx) * params[11] - 0.33
    for k in range(3):
        value = (
            lut[3 * q[k] + k]
            + params[3 * k] * float(q[(k + 1) % 3] - q[k])
            + params[3 * k + 1] * float(q[(k + 2) % 3] - q[k])
            + params[3 * k + 2] * r2 * float(q[k])
        )
        out[3 * n + k] = wp.uint8(wp.clamp(int(value + 0.5), 0, 255))


class CameraSet:
    """Capture full-frame native pinholes on CUDA. Export observations to owned host arrays.

    Keep the raw annotator views until the next draw. Access via raw() is explicitly
    lazy and issued on the same thread, before any subsequent render-product update.
    """

    def __init__(self, calibration, sizes, buf=None):
        def gpu(a):
            return wp.array(np.ascontiguousarray(a, "f").ravel(), device=device, dtype=wp.float32)

        self.sizes = sizes
        self.cal = {k: [gpu(a) for a in tup] for k, tup in calibration.items()}
        self.dst = {
            k: wp.empty(w * h * 3, dtype=wp.uint8, device=device) for k, (w, h) in sizes.items()
        }
        self.mailbox = None
        if buf is not None:
            self._map(buf)
        if self.mailbox is None:
            self.out = {
                k: wp.empty(w * h * 3, dtype=wp.uint8, device="cpu", pinned=True)
                for k, (w, h) in sizes.items()
            }
            self.host = {k: self.out[k].numpy().reshape(h, w, 3) for k, (w, h) in sizes.items()}
        print(
            "CUDA camera host buffer:",
            "pinned IPC" if self.mailbox is not None else "staging",
            flush=True,
        )
        self.source = {}
        self.views = {}

    def _map(self, buf):
        """Pin the private IPC page range once when the local driver supports it."""
        import ctypes as ct

        addr = ct.c_void_p(ct.addressof(ct.c_ubyte.from_buffer(buf)))
        try:
            driver = ct.CDLL("libcuda.so.1")
            register = driver.cuMemHostRegister_v2
            register.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_uint]
            unregister = driver.cuMemHostUnregister
            unregister.argtypes = [ct.c_void_p]
        except (OSError, AttributeError):
            return
        with wp.ScopedDevice(device):
            if register(addr, len(buf), 0) != 0:
                return
            try:
                offset = 0
                self.host = {}
                self.out = {}
                for k, (w, h) in self.sizes.items():
                    view = np.ndarray((h, w, 3), dtype="u1", buffer=buf, offset=offset)
                    self.host[k] = view
                    self.out[k] = wp.array(
                        ptr=view.ctypes.data,
                        shape=(view.size,),
                        dtype=wp.uint8,
                        device="cpu",
                        pinned=True,
                    )
                    offset += view.nbytes
                self.mailbox = (unregister, addr)
            except BaseException:
                unregister(addr)
                raise

    def close(self):
        if self.mailbox is not None:
            fn, addr = self.mailbox
            with wp.ScopedDevice(device):
                wp.synchronize_device(device)
                self.out.clear()
                self.host.clear()
                code = fn(addr)
                self.mailbox = None
                if code:
                    raise RuntimeError("Host unregistration failed: " + str(code))
        self.source.clear()
        self.views.clear()

    def resolve(self, annotators):
        t = clock()
        self.source = {k: a.get_data(device=device, do_array_copy=False) for k, a in annotators.items()}
        for k, img in self.source.items():
            w, h = self.sizes[k]
            if not (
                hasattr(img, "ptr")
                and img.ptr
                and img.device.is_cuda
                and img.is_contiguous
                and img.size * getattr(img.dtype, "_length_", 1) == w * h * 4
            ):
                raise ValueError(f"Unexpected CUDA pinhole layout on {k}")
            self.views[k] = wp.array(ptr=img.ptr, dtype=wp.uint8, shape=(h * w * 4,), device=device)
        # Annotators can publish from a different stream.
        wp.synchronize_device(device)
        u = clock()
        for k, img in self.views.items():
            w, h = self.sizes[k]
            wp.launch(
                sensor,
                dim=w * h,
                inputs=[img, *self.cal[k], w, h],
                outputs=[self.dst[k]],
                device=device,
            )
        wp.synchronize_device(device)
        v = clock()
        for k, out in self.out.items():
            wp.copy(out, self.dst[k])
        wp.synchronize_device(device)
        w = clock()
        return self.host, dict(read=(u - t) + (w - v), rgb=v - u, device_to_host=w - v, annotator=u - t)

    def raw(self):
        if not self.views:
            raise RuntimeError("No rendered pinholes yet")
        return {k: self.views[k].numpy().reshape(h, w, 4) for k, (w, h) in self.sizes.items()}
