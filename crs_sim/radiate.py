"""
Far-field radiation of a distributed third-order polarization (homogeneous medium).

For a source P(r) sampled on voxels of volume dV, the far field in direction u (unit vector) is

    E_far(u) ~ k^2 (I - u u) . sum_v P(r_v) exp(-i k u . r_v) dV

(Green's-function method of Cheng, Volkmer & Xie, JOSA B 2002, without interfaces).
Phase matching is automatic: the excitation phases are inside P(r).
The collected power through a cone of half-angle alpha around +z (forward) or -z (epi) is
the integral of |E_far|^2 over the solid angle.
"""
from __future__ import annotations
import numpy as np


def directions(alpha, ntheta=48, nphi=48, backward=False):
    th = (np.arange(ntheta) + 0.5) * alpha / ntheta
    ph = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    uz = -np.cos(TH) if backward else np.cos(TH)
    u = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), uz]).reshape(3, -1)
    dOmega = (np.sin(TH) * (alpha / ntheta) * (2 * np.pi / nphi)).ravel()
    return u, dOmega


def far_field(P, pts, k, u, dV=1.0, chunk=2048):
    """P, pts: (3, N); u: (3, M) unit vectors. Returns E_far (3, M)."""
    A = np.zeros((3, u.shape[1]), complex)
    for s in range(0, pts.shape[1], chunk):
        ph = np.exp(-1j * k * (u.T @ pts[:, s:s + chunk]))        # (M, n)
        A += (ph @ P[:, s:s + chunk].T).T
    A *= dV * k ** 2
    # transverse projection (I - u u) A
    return A - u * np.einsum("im,im->m", u, A)


def collected_power(Efar, dOmega):
    return float(np.sum(np.sum(np.abs(Efar) ** 2, axis=0) * dOmega))
