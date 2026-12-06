"""Core checks for crs_sim. Run:  python3 -m pytest tests   or   python3 tests/test_core.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from crs_sim import (Focus, pupil_linear, pupil_radial, pupil_azimuthal, signal_modes, lo_modes,
                     fisher_camera, fisher_gauss, directions)


def _line(f, L=3.0, n=401):
    s = np.linspace(-L, L, n)
    pts = np.zeros((3, n)); pts[0] = s
    return s, np.sum(np.abs(f.field(pts)) ** 2, 0)


def _fwhm(x, y):
    y = y / y.max(); i = np.where(y >= 0.5)[0]
    return x[i[-1]] - x[i[0]]


def test_airy_limit():
    f = Focus(0.8, 1.0, 0.3, pupil_linear(0.0), 48, 48)
    s, I = _line(f)
    assert abs(_fwhm(s, I) / (0.514 * 0.8 / 0.3) - 1) < 0.05


def test_radial_longitudinal_on_axis():
    f = Focus(0.8, 1.33, 1.2, pupil_radial(), 48, 48)
    E = f.field(np.zeros((3, 1)))[:, 0]
    assert abs(E[2]) ** 2 / np.sum(np.abs(E) ** 2) > 0.999


def test_azimuthal_dark_centre():
    f = Focus(0.8, 1.33, 1.2, pupil_azimuthal(), 48, 48)
    E = f.field(np.zeros((3, 1)))[:, 0]
    s, I = _line(f, 1.0)
    assert np.sum(np.abs(E) ** 2) < 1e-6 * I.max()


def test_optical_theorem():
    """Lossless dipole: extinction of the transmitted beam equals scattered power."""
    f = Focus(0.79, 1.33, 1.2, pupil_linear(0.0), 40, 40)
    k = f.k
    p = (1 / (-1j * k ** 3 / (6 * np.pi) + 0.37)) * f.field(np.zeros((3, 1)))
    lo = lo_modes(f)
    a = signal_modes(p, np.zeros((3, 1)), k, f.kdir_full, f.dOmega_full, 1.0)
    ext = -2 * np.real(np.sum(np.conj(lo) * a))
    u = np.hstack([directions(np.pi / 2 - 1e-6, 80, 40, b)[0] for b in (False, True)])
    d = np.hstack([directions(np.pi / 2 - 1e-6, 80, 40, b)[1] for b in (False, True)])
    sca = np.sum(np.abs(signal_modes(p, np.zeros((3, 1)), k, u, d, 1.0)) ** 2)
    assert abs(ext / sca - 1) < 1e-3


def test_gauss_equals_poisson_without_excess_noise():
    rng = np.random.default_rng(0)
    lo = rng.normal(size=(3, 50)) + 1j * rng.normal(size=(3, 50))
    a = 1e-3 * (rng.normal(size=(3, 50)) + 1j * rng.normal(size=(3, 50)))
    da = [a, 2 * a.conj()]
    J1 = fisher_camera(lo, a, da)
    J2 = fisher_gauss(lo, a, da, S=7.0)
    assert np.allclose(J2, 7.0 * J1, rtol=1e-10)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
