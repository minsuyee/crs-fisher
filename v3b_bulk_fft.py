"""
Convergence of bulk CSRS backward/forward ratio (RING pupils) with the FFT angular-spectrum solver.

Part A -- cross-check against the direct solver (same source window Lx = 2, Lz = 4 um):
          absolute forward power of bulk STD CARS, and B/F of bulk RING CSRS.
Part B -- sweep the lateral half-width Lx of the source window (Lz = 8 and 12 um).
Output: results/v3b_bulk_fft.json
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from crs_sim import (Focus, grid, pupil_linear, pupil_circular, pupil_azimuthal, P_cars, P_csrs,
                     wavelengths, directions, far_field, collected_power)
from crs_sim.bulkfft import Grid, angular_spectrum, field_plane, radiate_bulk

HERE = os.path.dirname(__file__)
n, NA = 1.33, 1.2
lam_p, lam_s = 0.79, 1.03
wl = wavelengths(lam_p, lam_s)
alpha = np.arcsin(NA / n)
PUP = {"STD": (pupil_linear(0.0), pupil_linear(0.0)),
       "RING": (pupil_circular(+1, 0.0, 0.5), pupil_azimuthal(0.7, 1.0))}
CH = {"CARS": (P_cars, wl["cars"]), "CSRS": (P_csrs, wl["csrs"])}


def soft(x, L, w):
    a = np.clip((L - np.abs(x)) / w, 0, 1)
    return np.sin(0.5 * np.pi * a) ** 2


def fft_run(pname, ch, Lx, Lz, dx=0.12, dz=0.06, margin=4.0):
    N = int(np.ceil(2 * (Lx + margin) / dx / 2) * 2)
    g = Grid(N, dx)
    Ap, kzp = angular_spectrum(g, lam_p, n, NA, PUP[pname][0])
    As, kzs = angular_spectrum(g, lam_s, n, NA, PUP[pname][1])
    wxy = soft(g.X, Lx, 0.6) * soft(g.Y, Lx, 0.6)
    Pf, lam_sig = CH[ch]
    zs = np.arange(-Lz, Lz + 1e-9, dz)

    def P_of_z(z):
        Ep = field_plane(Ap, kzp, z).reshape(3, -1)
        Es = field_plane(As, kzs, z).reshape(3, -1)
        return (Pf(Ep, Es).reshape(3, N, N)) * wxy * soft(z, Lz, 1.0)

    k_sig = 2 * np.pi * n / lam_sig
    r = radiate_bulk(g, P_of_z, zs, dz, k_sig, NA, n)
    r.update(N=N, B_over_F=r["backward"] / r["forward"])
    return r


def direct_run(pname, ch, Lx, Lz, NP, d_lat=0.12, d_ax=0.06):
    xr = np.arange(-Lx, Lx + 1e-9, d_lat)
    zr = np.arange(-Lz, Lz + 1e-9, d_ax)
    pts, _ = grid(xr, xr, zr)
    w = soft(pts[0], Lx, 0.6) * soft(pts[1], Lx, 0.6) * soft(pts[2], Lz, 1.0)
    fp = Focus(lam_p, n, NA, PUP[pname][0], NP, NP)
    fs = Focus(lam_s, n, NA, PUP[pname][1], NP, NP)
    Pf, lam_sig = CH[ch]
    P = Pf(fp.field(pts), fs.field(pts)) * w
    k = 2 * np.pi * n / lam_sig
    uf, df = directions(alpha, 48, 48, False)
    ub, db = directions(alpha, 48, 48, True)
    dV = d_lat ** 2 * d_ax
    F = collected_power(far_field(P, pts, k, uf, dV), df) / (16 * np.pi ** 2)
    B = collected_power(far_field(P, pts, k, ub, dV), db) / (16 * np.pi ** 2)
    return dict(forward=F, backward=B, B_over_F=B / F)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "AB"
    out_path = os.path.join(HERE, "results", "v3b_bulk_fft.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    t0 = time.time()
    if "A" in part:
        for pname, ch in (("STD", "CARS"), ("RING", "CSRS")):
            f = fft_run(pname, ch, 2.0, 4.0)
            d = direct_run(pname, ch, 2.0, 4.0, NP=48)
            res[f"A/{pname}/{ch}"] = dict(fft=f, direct_NP48=d,
                                          forward_ratio_fft_over_direct=f["forward"] / d["forward"])
            print(f"A {pname}/{ch}: FFT B/F={f['B_over_F']:.3e}  direct B/F={d['B_over_F']:.3e}  "
                  f"forward FFT/direct={f['forward'] / d['forward']:.3f}  ({time.time() - t0:.0f} s)",
                  flush=True)
            json.dump(res, open(out_path, "w"), indent=2)
    if "B" in part:
        for Lz in (8.0, 12.0):
            for Lx in (2.0, 3.0, 4.0, 6.0, 8.0):
                r = fft_run("RING", "CSRS", Lx, Lz)
                res[f"B/Lz={Lz}/Lx={Lx}"] = r
                print(f"B Lz={Lz} Lx={Lx} N={r['N']}: B/F={r['B_over_F']:.3f}  ({time.time() - t0:.0f} s)",
                      flush=True)
                json.dump(res, open(out_path, "w"), indent=2)
