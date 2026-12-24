"""Local Kit transport. Memory is process-private and never reused by an observation.

Large camera buffers travel through a bounded, inherited anonymous Linux file.
The pipe remains the synchronization mechanism and fallback. Both endpoints
synchronously complete one request before starting the next one.
"""

import mmap, os
import numpy as np
from time import perf_counter as clock


def mailbox(cfg):
    """Return a file descriptor for Popen.pass_fds or -1 on unsupported systems."""
    if not hasattr(os, "memfd_create") or not cfg.cameras:
        return -1
    from .model import RIG

    size = 4 * sum(int(w) * int(h) for w, h in (RIG[k]["size"] for k in cfg.cameras))
    fd = -1
    try:
        fd = os.memfd_create("sorbonne_camera")
        os.ftruncate(fd, size)
        return fd
    except OSError:
        if fd >= 0:
            os.close(fd)
        return -1


def attach(fd):
    if fd < 0:
        return None
    try:
        return mmap.mmap(fd, 0)
    finally:
        os.close(fd)


def store_image(buf, packet):
    if buf is None:
        return packet
    frames, times = packet
    size = sum(a.nbytes for a in frames.values())
    if size > len(buf):
        return packet
    layout = {}
    start = 0
    t = clock()
    for k, a in frames.items():
        assert a.dtype == np.uint8
        target = np.ndarray(a.shape, dtype=np.uint8, buffer=buf, offset=start)
        if target.ctypes.data != a.ctypes.data:
            np.copyto(target, a)
        layout[k] = a.shape
        start += a.nbytes
    return "shared", layout, times, clock() - t


def load_image(buf, packet):
    if len(packet) != 4 or packet[0] != "shared":
        return packet
    _, layout, times, write_s = packet
    frames = {}
    start = 0
    t = clock()
    for k, shape in layout.items():
        a = np.ndarray(shape, dtype=np.uint8, buffer=buf, offset=start)
        frames[k] = a.copy()
        start += a.nbytes
    times.update(mailbox=clock() - t + write_s)
    return frames, times


def compact(state):
    """Pack all contacts into two contiguous arrays with no precision change."""
    points = state["contacts"]
    if len(points) < 6:
        return state
    data = np.empty((len(points), 8), dtype=np.float64)
    names = []
    for i, c in enumerate(points):
        names.append((c["a"], c["b"]))
        data[i, :3] = c["pos"]
        data[i, 3:6] = c["normal"]
        data[i, 6] = c["separation"]
        data[i, 7] = c["normal_N"]
    return dict(state, contacts=(names, data))


def expand(state):
    if type(state["contacts"]) is list:
        return state
    names, values = state["contacts"]
    state["contacts"] = [
        dict(a=a, b=b, pos=v[:3], normal=v[3:6], separation=float(v[6]), normal_N=float(v[7]))
        for (a, b), v in zip(names, values)
    ]
    return state
