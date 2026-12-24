"""Passive zinc caps. No collision changes or geometry in the drilled recesses."""

from .paths import ART
import numpy as np


def heads():
    return dict(
        data=np.load(ART / "heads.npy", allow_pickle=False),
        owner="",
        path="/Detail/ZincCaps",
        material="Zinc",
        rough=0.29,
        metal=0.72,
        diffuse=[0.49, 0.47, 0.44],
        tex=None,
    )
