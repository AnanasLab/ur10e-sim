"""Shared fixed LEAP clock. Up refers to the viewer facing the displays."""

from .paths import ART, read
import numpy as np
from functools import lru_cache

FILES = ART / "leap"


@lru_cache(maxsize=1)
def collisions():
    return read(FILES / "collisions.json")


def records(raised):
    for r in read(FILES / "meshes.json"):
        k = r["name"]
        if k.startswith("paddle_") and k != "paddle_" + raised:
            continue
        tex = str(FILES / r["tex"]) if r["tex"] else None
        a = np.load(FILES / (k + ".npy"), allow_pickle=False)
        yield dict(
            data=a,
            path="/Props/clock/" + k,
            owner="clock",
            material=r["material"],
            diffuse=r["diffuse"],
            rough=r["rough"],
            metal=0.0,
            tex=tex,
        )
