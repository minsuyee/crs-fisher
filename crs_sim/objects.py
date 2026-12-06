"""Sampled objects for small-object Fisher-information calculations."""
import numpy as np
from .vecfocus import grid


def sphere(R, z0, ds, nsub=4):
    """Uniform sphere of radius R centred at (0, 0, z0), sampled on a cubic grid of spacing ds.

    The grid is exactly symmetric about the sphere centre (integer indices), and each voxel carries
    its partial volume, estimated from nsub^3 sub-samples. Returns points (3, N) and volume weights
    (N,) in um^3; multiply the source by the weights and call the radiation routines with dV = 1.
    """
    m = int(np.ceil(R / ds)) + 1
    i = np.arange(-m, m + 1) * ds
    sp, _ = grid(i, i, i)
    t = (np.arange(nsub) + 0.5) / nsub - 0.5
    w = np.zeros(sp.shape[1])
    for tx in t:
        for ty in t:
            for tz in t:
                w += ((sp[0] + tx * ds) ** 2 + (sp[1] + ty * ds) ** 2 + (sp[2] + tz * ds) ** 2 <= R ** 2)
    keep = w > 0
    sp = sp[:, keep].copy()
    sp[2] += z0
    return sp, (w[keep] / nsub ** 3) * ds ** 3
