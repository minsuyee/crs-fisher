r"""
Angular-spectrum (FFT) solver for extended chi(3) samples.

Why: for large source volumes the direct sums in ``vecfocus.Focus.field`` and ``radiate.far_field``
are slow, and a coarse pupil grid aliases the focal field at large radii (replica foci). Here both the
excitation fields and the radiated far field are computed on one periodic lateral grid:

  excitation   E(x, y, z) = sum_{kx,ky} A(kx, ky) exp(i (kx x + ky y + kz z)) dkx dky
               with A = apod * amp * (a_p e_theta + a_s e_phi) / (k^2 cos theta)   [dOmega = dk^2/(k^2 cos)]
  radiation    S(q_perp, +-) = sum_z FFT2[P](q_perp) exp(-+ i q_z z) dx^2 dz,  q_z = sqrt(k_sig^2 - q_perp^2)
               E_coef(u) = (k_sig^2 / 4 pi) (I - u u) . S
  power        sum |E_coef|^2 dOmega over the collection cone.

Same normalization as ``Focus`` (sum of Efar weights = dOmega) and ``radiate`` (with the 1/4pi of
``fisher.signal_modes``), so results are directly comparable.
"""
from __future__ import annotations
import numpy as np


class Grid:
    def __init__(self, N, dx):
        self.N, self.dx = N, dx
        self.x = np.fft.fftfreq(N) * N * dx                 # FFT-ordered positions
        self.k = 2 * np.pi * np.fft.fftfreq(N, dx)
        self.KX, self.KY = np.meshgrid(self.k, self.k, indexing="ij")
        self.X, self.Y = np.meshgrid(self.x, self.x, indexing="ij")
        self.dk = 2 * np.pi / (N * dx)


def angular_spectrum(g, lam, n, NA, pupil):
    """Vector angular spectrum A (3, N, N) and kz (N, N) on the grid, inside the NA."""
    k = 2 * np.pi * n / lam
    kp = np.hypot(g.KX, g.KY)
    s = np.clip(kp / k, 0, 1)
    inside = s <= NA / n
    th = np.arcsin(s)
    ph = np.arctan2(g.KY, g.KX)
    rho = s / (NA / n)
    a_p, a_s, amp = pupil(th, ph, rho)
    c = np.cos(th)
    e_th = np.stack([c * np.cos(ph), c * np.sin(ph), -np.sin(th)])
    e_ph = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)])
    A = np.sqrt(c) * amp * (a_p * e_th + a_s * e_ph) / (k ** 2 * np.where(c > 0, c, 1)) * g.dk ** 2
    A = A * inside
    kz = np.sqrt(np.maximum(k ** 2 - kp ** 2, 0))
    return A, kz


def field_plane(A, kz, z):
    """Field (3, N, N) at axial position z from the angular spectrum."""
    N = A.shape[-1]
    return np.fft.ifft2(A * np.exp(1j * kz * z), axes=(-2, -1)) * N * N


def radiate_bulk(g, P_of_z, zs, dz, k_sig, NA_coll, n):
    """Accumulate the 3-D Fourier transform of P(r) on the forward and backward Ewald caps.

    P_of_z(z) -> (3, N, N) source at plane z (already windowed).
    Returns dict with forward/backward power and the cap amplitudes.
    """
    kp = np.hypot(g.KX, g.KY)
    qz = np.sqrt(np.maximum(k_sig ** 2 - kp ** 2, 0))
    cap = kp <= k_sig * NA_coll / n
    Sf = np.zeros((3, g.N, g.N), complex)
    Sb = np.zeros((3, g.N, g.N), complex)
    for z in zs:
        F = np.fft.fft2(P_of_z(z), axes=(-2, -1)) * g.dx ** 2 * dz
        Sf += F * np.exp(-1j * qz * z)
        Sb += F * np.exp(+1j * qz * z)
    out = {}
    for name, S, sgn in (("forward", Sf, +1), ("backward", Sb, -1)):
        u = np.stack([g.KX / k_sig, g.KY / k_sig, sgn * qz / k_sig])
        Ec = (k_sig ** 2 / (4 * np.pi)) * (S - u * np.einsum("ixy,ixy->xy", u, S))
        cos = np.where(qz > 0, qz / k_sig, 1)
        dOm = g.dk ** 2 / (k_sig ** 2 * cos)
        out[name] = float(np.sum(np.sum(np.abs(Ec) ** 2, 0) * dOm * cap))
    return out
