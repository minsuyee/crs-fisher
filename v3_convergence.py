"""
Convergence study for bulk CSRS backward/forward ratio in the RING geometry
(circular pump, rho < 0.5; azimuthal Stokes ring, 0.7 < rho < 1; water, NA 1.2).

Each case varies one numerical parameter:
  Lx  lateral half-width of the source volume (um)     dl  lateral voxel (um)
  Lz  axial half-length (um)                            dz  axial voxel (um)
  NP  pupil samples per angle (theta and phi)           taper widths: 0.6 um lateral, 1 um axial
Output: results/v3_convergence.json (appended per case), printed table.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from crs_sim import (Focus, grid, pupil_circular, pupil_azimuthal, P_csrs, P_cars,
                     wavelengths, directions, far_field, collected_power)

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "results", "v3_convergence.json")
n, NA = 1.33, 1.2
lam_p, lam_s = 0.79, 1.03
wl = wavelengths(lam_p, lam_s)
alpha = np.arcsin(NA / n)

CASES = [
    dict(Lx=2.0, dl=0.12, Lz=4.0, dz=0.06, NP=36),    # baseline (= FAST run of v2)
    dict(Lx=2.0, dl=0.12, Lz=8.0, dz=0.06, NP=36),    # longer
    dict(Lx=2.0, dl=0.12, Lz=12.0, dz=0.06, NP=36),   # longer still
    dict(Lx=2.0, dl=0.12, Lz=8.0, dz=0.06, NP=56),    # finer pupil
    dict(Lx=3.0, dl=0.12, Lz=8.0, dz=0.06, NP=36),    # wider
    dict(Lx=2.0, dl=0.08, Lz=8.0, dz=0.04, NP=36),    # finer voxels
    dict(Lx=4.0, dl=0.12, Lz=8.0, dz=0.06, NP=36),    # wider still
    dict(Lx=5.0, dl=0.15, Lz=8.0, dz=0.06, NP=36),    # widest (coarser lateral voxel)
    dict(Lx=6.0, dl=0.15, Lz=8.0, dz=0.06, NP=36),    # widest
]


def soft(x, L, w):
    a = np.clip((L - np.abs(x)) / w, 0, 1)
    return np.sin(0.5 * np.pi * a) ** 2


def run(c, channel="CSRS"):
    xr = np.arange(-c["Lx"], c["Lx"] + 1e-9, c["dl"])
    zr = np.arange(-c["Lz"], c["Lz"] + 1e-9, c["dz"])
    pts, _ = grid(xr, xr, zr)
    w = soft(pts[0], c["Lx"], 0.6) * soft(pts[1], c["Lx"], 0.6) * soft(pts[2], c["Lz"], 1.0)
    dV = c["dl"] ** 2 * c["dz"]
    fp = Focus(lam_p, n, NA, pupil_circular(+1, 0.0, 0.5), c["NP"], c["NP"])
    fs = Focus(lam_s, n, NA, pupil_azimuthal(0.7, 1.0), c["NP"], c["NP"])
    Ep, Es = fp.field(pts), fs.field(pts)
    P = (P_csrs if channel == "CSRS" else P_cars)(Ep, Es) * w
    k = 2 * np.pi * n / (wl["csrs"] if channel == "CSRS" else wl["cars"])
    uf, df = directions(alpha, 40, 40, False)
    ub, db = directions(alpha, 40, 40, True)
    F = collected_power(far_field(P, pts, k, uf, dV), df)
    B = collected_power(far_field(P, pts, k, ub, dV), db)
    return F, B, pts.shape[1]


if __name__ == "__main__":
    which = [int(i) for i in sys.argv[1:]] or range(len(CASES))
    store = json.load(open(OUT)) if os.path.exists(OUT) else []
    for i in which:
        c = CASES[i]
        t0 = time.time()
        F, B, N = run(c)
        rec = dict(case=i, **c, voxels=N, forward=F, backward=B, B_over_F=B / F,
                   seconds=round(time.time() - t0, 1))
        store = [r for r in store if r["case"] != i] + [rec]
        json.dump(sorted(store, key=lambda r: r["case"]), open(OUT, "w"), indent=2)
        print(f"case {i}: {c}  voxels={N}  B/F={B / F:.3f}  ({rec['seconds']} s)", flush=True)
