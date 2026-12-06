"""
Detection models, Fisher information (FI) and quantum Fisher information (QFI) for CRS.

Far-field modes
---------------
Fields are expanded on a grid of far-field directions u_m with solid angles dOmega_m. A mode amplitude
a_m (3-vector, polarization) is the far-field coefficient times sqrt(dOmega_m), so that photon numbers
are proportional to sum_m |a_m|^2. A common constant (photons per unit |a|^2) cancels in all the
efficiency ratios reported here.

* Radiated signal (source P in a medium of wavenumber k):
      E_coef(u) = (1/4pi) k^2 (I - u u) . sum_v P(r_v) exp(-i k u.r_v) dV
* Transmitted driving beam with angular spectrum A(u) (Focus.field = sum_m A_m dOmega_m e^{ik u.r}):
      E_coef(u) = (-2 pi i / k) A(u)        (stationary-phase far field of a focused beam)
  This beam is the local oscillator (LO) of SRS: pump for SRL, Stokes for SRG.

Fisher information (Poisson noise, one channel per detector element)
      J_ab = sum_d  d_a mu_d  d_b mu_d / mu_d ,  mu_d = sum_{m in d} |a_LO,m + a_sig,m|^2
QFI for a coherent state (all modes, 4 pi)
      K_ab = 4 Re sum_m  (d_a a_m)^* . (d_b a_m)
"""
from __future__ import annotations
import numpy as np
from .radiate import far_field


def signal_modes(P, pts, k, u, dOmega, dV):
    return far_field(P, pts, k, u, dV) / (4 * np.pi) * np.sqrt(dOmega)


def lo_modes(focus):
    """LO mode amplitudes on the focus' own full pupil grid (forward hemisphere, up to its NA)."""
    A = focus.Efar_full / focus.dOmega_full
    return (-2j * np.pi / focus.k) * A * np.sqrt(focus.dOmega_full)


def fisher_camera(a_lo, a0, da, pixels=None):
    """FI matrix for a detector whose elements are groups of far-field modes.

    a_lo : (3, M) LO amplitudes (zeros for direct detection without a reference)
    a0   : (3, M) signal amplitudes at the working point
    da   : list of (3, M) derivatives of the signal amplitudes w.r.t. each parameter
    pixels : None -> every mode is its own pixel (pupil camera);
             "bucket" -> one detector summing all modes
    """
    tot = a_lo + a0
    mu = np.sum(np.abs(tot) ** 2, axis=0)                               # (M,)
    dmu = [2 * np.real(np.sum(np.conj(tot) * d, axis=0)) for d in da]    # each (M,)
    if pixels == "bucket":
        mu = np.array([mu.sum()])
        dmu = [np.array([d.sum()]) for d in dmu]
    ok = mu > 1e-300 * max(mu.max(), 1e-300)
    n = len(da)
    J = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            J[i, j] = np.sum(dmu[i][ok] * dmu[j][ok] / mu[ok])
    return J


def qfi(da_all):
    """QFI matrix from signal-amplitude derivatives on a 4 pi mode grid (list of (3, M))."""
    n = len(da_all)
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            K[i, j] = 4 * np.real(np.sum(np.conj(da_all[i]) * da_all[j]))
    return K


def crlb(J):
    """Diagonal of the inverse FI (inf where singular)."""
    try:
        if np.linalg.cond(J) > 1e12:
            raise np.linalg.LinAlgError
        return np.diag(np.linalg.inv(J))
    except np.linalg.LinAlgError:
        out = np.full(J.shape[0], np.inf)
        if J.shape[0] >= 1 and J[0, 0] > 0 and J.shape[0] == 1:
            out[0] = 1 / J[0, 0]
        return out


# --------------------------------------------------------------------------- technical noise
def fisher_gauss(a_lo, a0, da, S=1.0, pixels=None, rin=0.0, sigma_d=0.0):
    """Gaussian-approximation FI with shot, laser-intensity (RIN) and detector noise.

    S       photons per unit |a|^2 (absolute scale; sets shot noise relative to the other terms)
    rin     relative intensity noise of the LO over the detection bandwidth (fully correlated
            across pixels: covariance r^2 * mu_LO mu_LO^T)
    sigma_d detector noise per pixel, in photon-equivalent units (independent between pixels)
    pixels  None -> pupil camera (every mode a pixel); "bucket" -> one detector.

    J = dmu^T C^-1 dmu with C = diag(mu + sigma_d^2) + r^2 m m^T (Sherman-Morrison).
    The dependence of C on theta is neglected (valid when the signal is a small change).
    """
    tot = a_lo + a0
    mu = S * np.sum(np.abs(tot) ** 2, axis=0)
    m = S * np.sum(np.abs(a_lo) ** 2, axis=0)
    dmu = np.array([2 * S * np.real(np.sum(np.conj(tot) * d, axis=0)) for d in da])   # (n, M)
    if pixels == "bucket":
        mu, m = np.array([mu.sum()]), np.array([m.sum()])
        dmu = dmu.sum(axis=1, keepdims=True)
    Dg = mu + sigma_d ** 2
    ok = Dg > 0
    Dg, m, dmu = Dg[ok], m[ok], dmu[:, ok]
    Dinv_d = dmu / Dg                       # (n, M)
    J = dmu @ Dinv_d.T
    if rin > 0:
        Dinv_m = m / Dg
        u = dmu @ Dinv_m                    # (n,)
        J = J - (rin ** 2) * np.outer(u, u) / (1 + rin ** 2 * m @ Dinv_m)
    return J
