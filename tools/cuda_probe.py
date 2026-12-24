"""Loaded only in the isolated Isaac Kit process. No host read in the timed path."""

import time
import numpy as np
import warp as wp
from sorbonne.model import *

wp.init()
device = "cuda:0"

from sorbonne.cuda_sensor import sensor


def setup(g, cal):
    def gpu(a):
        return wp.array(np.ascontiguousarray(a, "f").ravel(), device=device, dtype=wp.float32)

    g.gpu = {k: [gpu(a) for a in tup] for k, tup in cal.items()}
    g.batch = []
    g.make_copy = False
    return dict(
        device=str(wp.get_device(device)), version=wp.__version__, name=wp.get_device(device).name
    )


def advance(g, links, cams, objects, stream=False):
    a = time.perf_counter()
    g.move(links, cams, objects)
    if not g.warm:
        for _ in range(14):
            g.draw(1)
        g.warm = True
    b = time.perf_counter()
    g.draw(1)
    c = time.perf_counter()
    src = {k: annot.get_data(device=device, do_array_copy=g.make_copy) for k, annot in g.rgb.items()}
    if not stream:
        wp.synchronize_device(device)
    d = time.perf_counter()
    obs = {}
    for k, p in src.items():
        w, h = g.sizes[k]
        if not hasattr(p, "ptr") or not p.device.is_cuda:
            raise TypeError((type(p), k))
        if not p.is_contiguous or p.size * getattr(p.dtype, "_length_", 1) != w * h * 4:
            raise ValueError((k, p.shape, str(p.dtype), p.strides, p.size))
        view = wp.array(ptr=p.ptr, dtype=wp.uint8, shape=(h * w * 4,), device=device)
        dest = wp.empty((h * w * 3,), dtype=wp.uint8, device=device)
        wp.launch(sensor, dim=w * h, inputs=[view, *g.gpu[k], w, h], outputs=[dest], device=device)
        obs[k] = dest
    wp.synchronize_device(device)
    e = time.perf_counter()
    g.raw_latest = src
    g.obs_latest = obs
    # Keep one full 15-frame batch on device for a Kit-local policy.
    g.batch.append(obs)
    if len(g.batch) > 15:
        g.batch.pop(0)
    return dict(update=b - a, render=c - b, read=d - c, rgb=e - d)


def check(g):
    # This is deliberately separate from advance. Never used in the timed loop.
    out = {}
    for k, p in g.raw_latest.items():
        w, h = g.sizes[k]
        a = wp.array(ptr=p.ptr, dtype=wp.uint8, shape=(h * w * 4,), device=device)
        out[k] = (
            a.numpy().reshape(h, w, 4).copy(),
            g.obs_latest[k].numpy().reshape(h, w, 3).copy(),
            dict(
                shape=p.shape,
                strides=p.strides,
                device=str(p.device),
                dtype=str(p.dtype),
                pointer=bool(p.ptr),
            ),
        )
    return out


def install():
    from sorbonne.rtx import RTX

    RTX.setup_dev = setup
    RTX.capture_dev = advance
    RTX.check_dev = check
