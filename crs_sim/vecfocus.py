r"""
Vectorial focusing (Richards--Wolf) for CRS excitation fields.

Conventions
-----------
* Lengths in micrometres. ``lam`` is the vacuum wavelength; the medium index is ``n``.
* The objective obeys the sine condition; pupil radius rho = sin(theta)/sin(alpha), 0..1.
* A pupil is described by a function ``pupil(theta, phi, rho) -> (a_p, a_s, amp)`` giving the
  complex p (radial) and s (azimuthal) components of the incident field and an extra amplitude
  mask. Ready-made pupils are provided below (linear x/y, circular, radial, azimuthal,
  with an optional annulus).
* Focal field (up to a constant):

    E(r) = \int_0^alpha \int_0^{2pi} sqrt(cos th) amp (a_p e_theta + a_s e_phi)
           exp(i k [x sin th cos ph + y sin th sin ph + z cos th]) sin th dth dph

  with e_theta = (cos th cos ph, cos th sin ph, -sin th), e_phi = (-sin ph, cos ph, 0).
"""
from __future__ import annotations
import numpy as np


# --------------------------------------------------------------------------- pupils
EDGE = 0.0   # soft-edge width of annular pupils (in units of rho); 0 = hard edges


def _step(x, w):
    """Smooth step 0 -> 1 over [-w/2, w/2] (hard step if w == 0)."""
    if w <= 0:
        return (x >= 0).astype(float)
    t = np.clip(x / w + 0.5, 0, 1)
    return np.sin(0.5 * np.pi * t) ** 2


def _annulus(rho, r_in=0.0, r_out=1.0):
    """Pupil mask r_in <= rho <= r_out, edges softened by ``EDGE`` (module setting, centred on the
    nominal radius). The NA itself (rho = 1) is always a hard limit."""
    w = EDGE
    inner = _step(rho - r_in, w) if r_in > 0 else np.ones_like(rho)
    return inner * _step(r_out - rho, w) * (rho <= 1)


def pupil_linear(angle=0.0, r_in=0.0, r_out=1.0):
    """Linear polarization at ``angle`` (rad) from x."""
    def f(th, ph, rho):
        ex, ey = np.cos(angle), np.sin(angle)
        a_p = ex * np.cos(ph) + ey * np.sin(ph)
        a_s = -ex * np.sin(ph) + ey * np.cos(ph)
        return a_p, a_s, _annulus(rho, r_in, r_out)
    return f


def pupil_circular(handed=+1, r_in=0.0, r_out=1.0):
    """Circular polarization (ex, ey) = (1, i*handed)/sqrt2."""
    def f(th, ph, rho):
        ex, ey = 1 / np.sqrt(2), 1j * handed / np.sqrt(2)
        a_p = ex * np.cos(ph) + ey * np.sin(ph)
        a_s = -ex * np.sin(ph) + ey * np.cos(ph)
        return a_p, a_s, _annulus(rho, r_in, r_out)
    return f


def pupil_radial(r_in=0.0, r_out=1.0):
    def f(th, ph, rho):
        return np.ones_like(th), np.zeros_like(th), _annulus(rho, r_in, r_out)
    return f


def pupil_azimuthal(r_in=0.0, r_out=1.0):
    def f(th, ph, rho):
        return np.zeros_like(th), np.ones_like(th), _annulus(rho, r_in, r_out)
    return f


# --------------------------------------------------------------------------- focusing
class Focus:
    """Pre-computed angular spectrum of one focused beam."""

    def __init__(self, lam, n, NA, pupil, ntheta=72, nphi=72, gauss_fill=None):
        if NA >= n:
            raise ValueError("NA must be smaller than n")
        self.lam, self.n, self.NA = lam, n, NA
        self.k = 2 * np.pi * n / lam
        alpha = np.arcsin(NA / n)
        # midpoint rule in theta and phi
        th = (np.arange(ntheta) + 0.5) * alpha / ntheta
        ph = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
        TH, PH = np.meshgrid(th, ph, indexing="ij")
        rho = np.sin(TH) / np.sin(alpha)
        a_p, a_s, amp = pupil(TH, PH, rho)
        if gauss_fill is not None:                      # Gaussian overfilling, w0/pupil radius
            amp = amp * np.exp(-(rho / gauss_fill) ** 2)
        e_th = np.stack([np.cos(TH) * np.cos(PH), np.cos(TH) * np.sin(PH), -np.sin(TH)])
        e_ph = np.stack([-np.sin(PH), np.cos(PH), np.zeros_like(PH)])
        apod = np.sqrt(np.cos(TH))
        w = np.sin(TH) * (alpha / ntheta) * (2 * np.pi / nphi)
        Efar = apod * amp * (a_p * e_th + a_s * e_ph) * w   # (3, ntheta, nphi)
        # full-grid copies (used as the local-oscillator angular spectrum in detection)
        self.Efar_full = Efar.reshape(3, -1)
        self.dOmega_full = w.ravel()
        self.kdir_full = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH),
                                   np.cos(TH)]).reshape(3, -1)
        keep = (amp != 0).ravel()
        self.Efar = Efar.reshape(3, -1)[:, keep]           # (3, M)
        self.kdir = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)]
                             ).reshape(3, -1)[:, keep]      # unit vectors (3, M)

    def field(self, pts, chunk=4096):
        """Field at points ``pts`` (3, N). Returns complex (3, N)."""
        pts = np.asarray(pts, float)
        out = np.empty((3, pts.shape[1]), complex)
        kv = self.k * self.kdir                              # (3, M)
        for s in range(0, pts.shape[1], chunk):
            ph = np.exp(1j * (pts[:, s:s + chunk].T @ kv))   # (n, M)
            out[:, s:s + chunk] = (ph @ self.Efar.T).T
        return out


def grid(xr, yr, zr):
    """Convenience: flattened grid from 1-D coordinate arrays."""
    X, Y, Z = np.meshgrid(xr, yr, zr, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()]), X.shape
