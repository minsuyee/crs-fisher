"""
Third-order polarization for the four CRS channels in an isotropic medium.

An isotropic chi(3) tensor has three independent parts:

    chi_ijkl = c1 d_ij d_kl + c2 d_ik d_jl + c3 d_il d_jk

so that for input fields a, b, c (contracted with indices j, k, l)

    P = c1 * a (b . c) + c2 * b (a . c) + c3 * c (a . b)

Default: fully symmetric (Kleinman) tensor, c1 = c2 = c3 = 1/3, so chi_1111 = 1 and the result
does not depend on the index-ordering convention. For a Raman band with depolarization ratio rho
use ``iso_coeffs(rho)``; the ordering convention (which input pairs carry the Raman resonance) must
then be checked against Cheng, Volkmer & Xie, JOSA B 19, 1363 (2002) before quantitative use.
"""
from __future__ import annotations
import numpy as np


def iso_coeffs(rho=1 / 3):
    """(c1, c2, c3) with chi_1111 = 1 for depolarization ratio rho.
    c1 = c2 = rho, c3 = 1 - 2 rho  (rho = 1/3 gives the Kleinman-symmetric tensor)."""
    return rho, rho, 1 - 2 * rho


def _dot(u, v):                      # bilinear (no conjugation), shape (3,N)x(3,N)->(N,)
    return np.einsum("in,in->n", u, v)


def contract(a, b, c, coeffs=(1 / 3, 1 / 3, 1 / 3)):
    c1, c2, c3 = coeffs
    return c1 * a * _dot(b, c) + c2 * b * _dot(a, c) + c3 * c * _dot(a, b)


# Source polarizations (field arguments are the complex focal fields, shape (3, N)).
def P_cars(Ep, Es, coeffs=(1 / 3, 1 / 3, 1 / 3)):
    """At 2wp - ws:  chi E_p E_p E_s*"""
    return contract(Ep, Ep, np.conj(Es), coeffs)


def P_csrs(Ep, Es, coeffs=(1 / 3, 1 / 3, 1 / 3)):
    """At 2ws - wp:  chi E_s E_s E_p*"""
    return contract(Es, Es, np.conj(Ep), coeffs)


def P_srg(Ep, Es, coeffs=(1 / 3, 1 / 3, 1 / 3)):
    """At ws (gain on Stokes):  chi E_p E_p* E_s ;  multiply by the imaginary Raman part outside."""
    return contract(Ep, np.conj(Ep), Es, coeffs)


def P_srl(Ep, Es, coeffs=(1 / 3, 1 / 3, 1 / 3)):
    """At wp (loss on pump):  chi E_s E_s* E_p"""
    return contract(Es, np.conj(Es), Ep, coeffs)


def wavelengths(lam_p, lam_s):
    """Signal vacuum wavelengths (um) and Raman shift (cm^-1)."""
    lam_as = 1 / (2 / lam_p - 1 / lam_s)
    lam_cs = 1 / (2 / lam_s - 1 / lam_p)
    shift = (1 / lam_p - 1 / lam_s) * 1e4
    return dict(cars=lam_as, csrs=lam_cs, srg=lam_s, srl=lam_p, shift_cm=shift)
