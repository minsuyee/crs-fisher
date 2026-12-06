"""
Bulk CSRS backward/forward ratio versus the outer edge of the Stokes ring (FFT solver, converged).

Finding from v3/v3b: the backward CSRS signal of a bulk sample comes from the steepest Stokes angles,
so the ratio depends sharply on the ring's outer radius. A hard edge exactly at the NA converges very
slowly numerically; here every edge is softened (EDGE = 0.02 in rho) and the outer radius is swept.

Pupils: pump circular, rho < 0.5; Stokes azimuthal, 0.7 < rho < r_out. Water, NA 1.2.
Variants: no dispersion (n = 1.33) and water dispersion (Daimon & Masumura 2007 Sellmeier, 20 C;
extrapolated beyond 1.13 um for the CSRS wavelength -- treat as indicative).
Checks: grid size (margin), voxel size and source window (Lx, Lz) at one radius.
The axial window must be long (Lz >= 8 um): shorter windows add a spurious backward floor from
the soft end faces of the source volume (see results checks).
Outputs: results/v3c_ring_sweep.json, figures/v3c_ring_sweep.png
"""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import crs_sim.vecfocus as vf
from crs_sim import P_csrs, P_cars, wavelengths
from crs_sim.bulkfft import Grid, angular_spectrum, field_plane, radiate_bulk

HERE = os.path.dirname(__file__)
NA = 1.2
lam_p, lam_s = 0.79, 1.03
wl = wavelengths(lam_p, lam_s)
vf.EDGE = 0.02


def n_water(lam):
    A = [5.684027565e-1, 1.726177391e-1, 2.086189578e-2, 1.130748688e-1]
    B = [5.101829712e-3, 1.821153936e-2, 2.620722293e-2, 1.069792721e1]
    l2 = lam ** 2
    return float(np.sqrt(1 + sum(a * l2 / (l2 - b) for a, b in zip(A, B))))


def soft(x, L, w):
    a = np.clip((L - np.abs(x)) / w, 0, 1)
    return np.sin(0.5 * np.pi * a) ** 2


def run(r_out, disp=False, Lx=2.0, Lz=12.0, margin=20.0, dx=0.12, dz=0.06, ch="CSRS"):
    lam_sig = wl["csrs"] if ch == "CSRS" else wl["cars"]
    n_p, n_s, n_sig = (n_water(lam_p), n_water(lam_s), n_water(lam_sig)) if disp else (1.33,) * 3
    N = int(np.ceil(2 * (Lx + margin) / dx / 2) * 2)
    g = Grid(N, dx)
    Ap, kzp = angular_spectrum(g, lam_p, n_p, NA, vf.pupil_circular(+1, 0.0, 0.5))
    As, kzs = angular_spectrum(g, lam_s, n_s, NA, vf.pupil_azimuthal(0.7, r_out))
    # fixed incident power for every pupil: normalize the axial energy flux of each beam,
    # proportional to sum |A|^2 kz/k over the angular spectrum (not the focal-plane integral of |E|^2,
    # which misses the cos(theta) obliquity factor at high NA)
    for A, kz, lam, nn in ((Ap, kzp, lam_p, n_p), (As, kzs, lam_s, n_s)):
        k = 2 * np.pi * nn / lam
        A /= np.sqrt(np.sum(np.sum(np.abs(A) ** 2, 0) * kz / k))
    wxy = soft(g.X, Lx, 0.6) * soft(g.Y, Lx, 0.6)
    Pf = P_csrs if ch == "CSRS" else P_cars

    def P_of_z(z):
        Ep = field_plane(Ap, kzp, z).reshape(3, -1)
        Es = field_plane(As, kzs, z).reshape(3, -1)
        return Pf(Ep, Es).reshape(3, N, N) * wxy * soft(z, Lz, 1.0)

    zs = np.arange(-Lz, Lz + 1e-9, dz)
    r = radiate_bulk(g, P_of_z, zs, dz, 2 * np.pi * n_sig / lam_sig, NA, n_sig)
    return dict(F=r["forward"], B=r["backward"], BF=r["backward"] / r["forward"])


def plot(res):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for key, lab, col in (("no_dispersion", "n = 1.33 (no dispersion)", "#c0504d"),
                          ("dispersion", "water dispersion", "#2f5d8a")):
        xs = [float(k) for k in res[key]]
        ax.semilogy([NA * x for x in xs], list(res[key].values()), "o-", color=col, label=lab)
    ax.axhline(1, color="k", lw=0.6, ls="--")
    ax.set_xlabel("outer NA of the Stokes ring (inner edge at NA 0.84)")
    ax.set_ylabel("bulk CSRS backward / forward")
    ax.set_title("Backward CSRS comes from the steepest Stokes angles\n"
                 "(pump: circular, NA < 0.6; Stokes: azimuthal ring; water, collection NA 1.2)",
                 fontsize=9.5)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(lw=0.4, alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "v3c_ring_sweep.png"), dpi=300)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(json.load(open(os.path.join(HERE, "results", "v3c_ring_sweep.json"))))
        sys.exit(0)
    t0 = time.time()
    res = dict(meta=dict(NA=NA, lam_p=lam_p, lam_s=lam_s, lam_csrs=wl["csrs"], edge=vf.EDGE,
                         n_disp={str(l): n_water(l) for l in (lam_p, lam_s, wl["csrs"])}))
    # numerical checks at r_out = 0.97 (transition region) and 0.99 (high-ratio region).
    # The B/F ratio does not depend on the power normalization; --reuse-checks copies them from the
    # existing result file instead of recomputing (about 8 min).
    old = {}
    if "--reuse-checks" in sys.argv:
        old = json.load(open(os.path.join(HERE, "results", "v3c_ring_sweep.json")))
    for r0 in (0.97, 0.99):
        if f"checks_r_out_{r0}" in old:
            res[f"checks_r_out_{r0}"] = old[f"checks_r_out_{r0}"]
            continue
        checks = {}
        for m in (10, 20, 30):
            checks[f"margin={m}"] = run(r0, margin=m)["BF"]
        checks["Lx=4"] = run(r0, Lx=4.0)["BF"]
        checks["Lz=16"] = run(r0, Lz=16.0)["BF"]
        checks["dx=0.08,dz=0.04"] = run(r0, dx=0.08, dz=0.04)["BF"]
        for e in (0.01, 0.04):
            vf.EDGE = e
            checks[f"edge={e}"] = run(r0)["BF"]
        vf.EDGE = 0.02
        res[f"checks_r_out_{r0}"] = checks
        print(r0, "checks:", {k: round(v, 5) for k, v in checks.items()}, f"({time.time() - t0:.0f} s)",
              flush=True)
    radii = [0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.97, 0.98, 0.99, 1.00]
    for disp in (False, True):
        key = "dispersion" if disp else "no_dispersion"
        rr = {str(r): run(r, disp=disp) for r in radii}
        res[key] = {k: v["BF"] for k, v in rr.items()}
        res[key + "_FB"] = {k: dict(F=v["F"], B=v["B"]) for k, v in rr.items()}
        print(key, {k: f"{v:.3g}" for k, v in res[key].items()}, f"({time.time() - t0:.0f} s)", flush=True)
    res["CARS_no_dispersion"] = {str(r): run(r, ch="CARS")["BF"] for r in (0.9, 0.97, 1.0)}
    print("CARS", res["CARS_no_dispersion"], flush=True)
    json.dump(res, open(os.path.join(HERE, "results", "v3c_ring_sweep.json"), "w"), indent=2)

    plot(res)
    print("done", f"{time.time() - t0:.0f} s")
