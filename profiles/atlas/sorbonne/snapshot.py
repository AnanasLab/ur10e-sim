"""Lossless episode files for the default replay and array-based task states.
No executable object deserialization. File names need no special suffix.
"""

import json, base64, os, uuid, hashlib
import numpy as np
from pathlib import Path


def pack(x):
    if x is None or type(x) in (str, int, float, bool):
        return x
    if isinstance(x, np.generic):
        return pack(x.item())
    if isinstance(x, np.ndarray):
        if x.dtype.kind not in "buifc":
            raise TypeError("Expected a numeric ndarray")
        return ["array", x.dtype.str, x.shape, base64.b64encode(x.tobytes(order="C")).decode("ascii")]
    if isinstance(x, dict):
        return ["dict", [[pack(k), pack(v)] for k, v in x.items()]]
    if isinstance(x, list):
        return ["list", [pack(v) for v in x]]
    if isinstance(x, tuple):
        return ["tuple", [pack(v) for v in x]]
    if isinstance(x, np.random.Generator):
        return ["generator", pack(x.bit_generator.state)]
    raise TypeError(
        "Implement task.state() and task.load() with plain containers or numerical arrays: "
        + str(type(x))
    )


def unpack(x):
    if not isinstance(x, list):
        return x
    if x[0] == "array":
        t = np.dtype(x[1])
        if t.kind not in "buifc":
            raise ValueError("Non-numeric array")
        return np.frombuffer(base64.b64decode(x[3], validate=True), dtype=t).reshape(x[2]).copy()
    if x[0] == "dict":
        return {unpack(k): unpack(v) for k, v in x[1]}
    if x[0] == "list":
        return [unpack(v) for v in x[1]]
    if x[0] == "tuple":
        return tuple(unpack(v) for v in x[1])
    if x[0] == "generator":
        s = unpack(x[1])
        types = {
            c.__name__: c
            for c in [
                np.random.PCG64,
                np.random.PCG64DXSM,
                np.random.MT19937,
                np.random.Philox,
                np.random.SFC64,
            ]
        }
        g = np.random.Generator(types[s["bit_generator"]]())
        g.bit_generator.state = s
        return g
    raise ValueError("Unknown snapshot field")


def save_state(path, state):
    path = Path(path)
    payload = json.dumps(
        pack(state), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(payload).hexdigest()
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    with tmp.open("xb") as f:
        f.write(b"Sorbonne-2 " + identity.encode("ascii") + b"\n")
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    return identity


def load_state(path):
    with open(path, "rb") as f:
        header = f.readline(128)
        payload = f.read()
    if header != b"Sorbonne-2 " + hashlib.sha256(payload).hexdigest().encode("ascii") + b"\n":
        raise ValueError("Unknown or incomplete episode file")
    return unpack(json.loads(payload))


def checkpoint_digest(state, cache):
    """Bind the optional native vector to both the start and the complete action history."""
    keys = (
        "engine",
        "physics_hz",
        "hz",
        "robot",
        "chess",
        "seed",
        "initial",
        "commands",
        "tick",
        "q",
        "pre",
        "objects",
    )
    data = [state[k] for k in keys] + [cache]
    return hashlib.sha256(
        json.dumps(pack(data), allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()
