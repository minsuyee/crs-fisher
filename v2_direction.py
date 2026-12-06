"""
Validation 2 -- where does the CRS signal go? (forward vs epi)

Steps 1-3 of the workflow: vectorial focus -> chi(3) source -> far-field radiation.

Configurations (water, n = 1.33, NA 1.2 excitation and collection on both sides):
  STD : pump and Stokes both x-polarized, full aperture
  RING: pump circular, central disc (rho < 0.5); Stokes azimuthal ring (0.7 < rho < 1)
        -- a geometry in the spirit of epi-CSRS pupil engineering (Acharyya et al. 2026)
Objects:
  bulk  : homogeneous chi(3), large volume with soft edges
  sphere: chi(3) sphere of radius 0.15 um at the focus
Channels: CARS and CSRS (pump 0.79 um, Stokes 1.03 um -> ~2950 cm^-1).

Expected from the literature: bulk CARS radiates almost only forward; a small object radiates
in both directions (Cheng, Volkmer & Xie 2002). Annular Stokes reduces the axial wavevector of
the CSRS driving term and should raise the backward share (Heuke et al. 2023).
Outputs: results/v2_direction.json, figures/v2_direction.png
"""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from crs_sim import (Focus, grid, pupil_linear, pupil_circular, pupil_azimuthal,
                     P_cars, P_csrs, wavelengths, directions, far_field, collected_power)

HERE = os.path.dirname(__file__)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

n, NA = 1.33, 1.2
lam_p, lam_s = 0.79, 1.03
wl = wavelengths(lam_p, lam_s)
alpha = np.arcsin(NA / n)
NP = int(os.environ.get("NPUPIL", 48))          # pupil samples per angle
FAST = os.environ.get("FAST", "0") == "1"

configs = {
    "STD": (pupil_linear(0.0), pupil_linear(0.0)),
    "RING": (pupil_circular(+1, 0.0, 0.5), pupil_azimuthal(0.7, 1.0)),
}


def soft(x, L, w):
    """1 inside |x| < L - w, cosine taper to 0 at |x| = L."""
    a = np.clip((L - np.abs(x)) / w, 0, 1)
    return np.sin(0.5 * np.pi * a) ** 2


def objects():
    d_lat, d_ax = (0.12, 0.06) if FAST else (0.08, 0.04)
    Lx, Lz = 2.0, 4.0
    xr = np.arange(-Lx, Lx + 1e-9, d_lat)
    zr = np.arange(-Lz, Lz + 1e-9, d_ax)
    pts, _ = grid(xr, xr, zr)
    wgt = soft(pts[0], Lx, 0.6) * soft(pts[1], Lx, 0.6) * soft(pts[2], Lz, 1.0)
    bulk = (pts, wgt, d_lat * d_lat * d_ax)
    ds = 0.025
    sr = np.arange(-0.15, 0.15 + 1e-9, ds)
    sp, _ = grid(sr, sr, sr)
    inside = np.sum(sp ** 2, 0) <= 0.15 ** 2
    sphere = (sp[:, inside], np.ones(inside.sum()), ds ** 3)
    return {"bulk": bulk, "sphere": sphere}


u_f, dO_f = directions(alpha, 40, 40, backward=False)
u_b, dO_b = directions(alpha, 40, 40, backward=True)
results = {}
t0 = time.time()
for oname, (pts, wgt, dV) in objects().items():
    for cname, (pp, ps) in configs.items():
        fp = Focus(lam_p, n, NA, pp, NP, NP)
        fs = Focus(lam_s, n, NA, ps, NP, NP)
        Ep, Es = fp.field(pts), fs.field(pts)
        for ch, Pfun, lam_sig in [("CARS", P_cars, wl["cars"]), ("CSRS", P_csrs, wl["csrs"])]:
            P = Pfun(Ep, Es) * wgt
            k = 2 * np.pi * n / lam_sig
            F = collected_power(far_field(P, pts, k, u_f, dV), dO_f)
            B = collected_power(far_field(P, pts, k, u_b, dV), dO_b)
            key = f"{oname}/{cname}/{ch}"
            results[key] = dict(forward=F, backward=B, B_over_F=B / F)
            print(f"{key:22s} B/F = {B / F:.3e}   ({time.time() - t0:.0f} s)", flush=True)

meta = dict(n=n, NA=NA, lam_p=lam_p, lam_s=lam_s, lam_cars=wl["cars"], lam_csrs=wl["csrs"],
            shift_cm=wl["shift_cm"], npupil=NP, fast=FAST)
with open(os.path.join(HERE, "results", "v2_direction.json"), "w") as fh:
    json.dump(dict(meta=meta, results=results), fh, indent=2)

# figure: backward/forward ratio, log scale
labels = list(results.keys())
vals = [results[k]["B_over_F"] for k in labels]
fig, ax = plt.subplots(figsize=(8, 3.6))
cols = ["#3b6ea5" if "CARS" in k else "#c0504d" for k in labels]
ax.barh(range(len(vals)), vals, color=cols)
ax.set_xscale("log")
ax.set_yticks(range(len(vals)))
ax.set_yticklabels(labels, fontsize=9)
ax.invert_yaxis()
ax.axvline(1, color="k", lw=0.8, ls="--")
ax.set_xlabel("backward / forward collected power (NA 1.2 each side)")
ax.set_title(f"CARS (blue) and CSRS (red), {wl['shift_cm']:.0f} cm$^{{-1}}$", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "v2_direction.png"), dpi=150)
print("done", f"{time.time() - t0:.0f} s")
