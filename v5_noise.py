"""
Technical noise and the non-resonant background in the Fisher-information picture.

N1  Detector noise in epi-CSRS (ring pupils, chi(3) sphere r = 0.5 um at focus): FI on concentration
    versus the number of detected signal photons per sample (single detector), direct detection versus
    an in-phase, mode-matched external LO. Detector-noise levels are assumed values (parameter study);
    no experimental operating point is implied. Includes a check of the fixed-covariance Gaussian
    approximation against the exact Poisson-plus-Gaussian likelihood at low photon numbers.
N2  Laser intensity noise (RIN) in forward SRL (standard pupils, sphere r = 0.15 um): FI penalty versus
    RIN for a single photodiode and for a pupil camera (RIN fully correlated across pixels).
N3  Non-resonant background of the surrounding medium as an uncontrolled LO in forward/epi CARS
    (standard pupils, sphere r = 0.15 um in a medium with chi_NR = q): FI versus the phase psi of the
    resonant susceptibility (psi = 90 deg on resonance), with and without detector noise.
Outputs: results/v5_noise.json, figures/v5_noise.png
"""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from crs_sim import (sphere, Focus, grid, pupil_linear, pupil_circular, pupil_azimuthal, P_cars, P_csrs,
                     P_srl, wavelengths, directions, signal_modes, lo_modes, fisher_gauss)

HERE = os.path.dirname(__file__)
n, NA = 1.33, 1.2
lam_p, lam_s = 0.79, 1.03
wl = wavelengths(lam_p, lam_s)
alpha = np.arcsin(NA / n)
NT = 32
U4 = np.hstack([directions(np.pi / 2 - 1e-6, 2 * NT, NT, b)[0] for b in (False, True)])
D4 = np.hstack([directions(np.pi / 2 - 1e-6, 2 * NT, NT, b)[1] for b in (False, True)])
UB, DB = directions(alpha, NT, NT, True)
t0 = time.time()
OUT = {}


def soft(x, L, w):
    a = np.clip((L - np.abs(x)) / w, 0, 1)
    return np.sin(0.5 * np.pi * a) ** 2


# ----------------------------------------------------------------------------------------- N1
fp = Focus(lam_p, n, NA, pupil_circular(+1, 0.0, 0.5), NT, NT)
fs = Focus(lam_s, n, NA, pupil_azimuthal(0.7, 1.0), NT, NT)
pts, wV = sphere(0.5, 0.0, 0.05)
dV = 1.0
P = -1j * P_csrs(fp.field(pts), fs.field(pts)) * wV   # CSRS sees chi_R* (sign irrelevant here)
k = 2 * np.pi * n / wl["csrs"]
a_epi = signal_modes(P, pts, k, UB, DB, dV)
a_4pi = signal_modes(P, pts, k, U4, D4, dV)
coll = np.sum(np.abs(a_epi) ** 2)
N_det = np.logspace(0, 6, 31)
sig_list = [0.0, 30.0, 100.0, 300.0]
N1 = {"N_det": N_det.tolist(), "direct": {}, "matched_ref_NLO=1e6": {}}
for sd in sig_list:
    eh, et = [], []
    for N in N_det:
        S = N / coll
        K = 4 * S * np.sum(np.abs(a_4pi) ** 2)
        Jh = fisher_gauss(np.zeros_like(a_epi), a_epi, [a_epi], S, "bucket", 0.0, sd)[0, 0]
        lo = a_epi / np.sqrt(coll) * np.sqrt(1e6 / S)          # mode-matched, in phase, 1e6 photons
        Jt = fisher_gauss(lo, a_epi, [a_epi], S, "bucket", 0.0, sd)[0, 0]
        eh.append(Jh / K); et.append(Jt / K)
    N1["direct"][str(sd)] = eh
    N1["matched_ref_NLO=1e6"][str(sd)] = et
N1["epi_share_of_QFI"] = float(coll / np.sum(np.abs(a_4pi) ** 2))


def exact_fi_mu(mu, sd):
    """FI on the mean mu of x = Poisson(mu) + Normal(0, sd^2), by direct numerical integration."""
    from math import lgamma
    span = 12 * np.sqrt(mu + sd ** 2) + 12
    x = np.linspace(max(-6 * sd - 5, mu - span), mu + span, 6001)
    nmax = int(mu + 12 * np.sqrt(mu) + 30)
    nn = np.arange(0, nmax + 1)
    logp = nn * np.log(mu) - mu - np.array([lgamma(k + 1) for k in nn])
    pn = np.exp(logp)
    dpn = pn * (nn / mu - 1)                                    # d/dmu of Poisson pmf
    ker = np.exp(-0.5 * ((x[None, :] - nn[:, None]) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    p = pn @ ker
    dp = dpn @ ker
    m = p > 1e-300
    trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trap(dp[m] ** 2 / p[m], x[m]))


chk = {}
for sd in (30.0, 100.0):
    for mu in (10.0, 100.0, 1000.0, 5000.0):
        approx = 1 / (mu + sd ** 2)                              # fixed-covariance Gaussian (mean term)
        full_gauss = approx + 0.5 / (mu + sd ** 2) ** 2           # + covariance term
        chk[f"sd={sd}/mu={mu}"] = dict(exact=exact_fi_mu(mu, sd), fixed_cov=approx, gauss_full=full_gauss)
# low-count point of the dotted curves in Fig. 5(c): total mean 10 photons, sigma_d = 3
chk["sd=3.0/mu=10.0"] = dict(exact=exact_fi_mu(10.0, 3.0), fixed_cov=1 / 19.0, gauss_full=1 / 19.0 + 0.5 / 19.0 ** 2)
N1["likelihood_check"] = chk
OUT["N1"] = N1
print(f"N1 done ({time.time() - t0:.0f} s); epi share {N1['epi_share_of_QFI']:.3f}", flush=True)

# ----------------------------------------------------------------------------------------- N2
fp = Focus(lam_p, n, NA, pupil_linear(0.0), NT, NT)
fs = Focus(lam_s, n, NA, pupil_linear(0.0), NT, NT)
pts, wV = sphere(0.15, 0.2, 0.025)
dV = 1.0
P = 1j * P_srl(fp.field(pts), fs.field(pts)) * wV
k = 2 * np.pi * n / lam_p
a1 = signal_modes(P, pts, k, fp.kdir_full, fp.dOmega_full, dV)
lo = lo_modes(fp)
N_LO = 1e10
S = N_LO / np.sum(np.abs(lo) ** 2)
cs = 1e-6 * np.abs(lo).max() / np.abs(a1).max()
rins = np.logspace(-9, -3, 25)
N2 = {"N_LO": N_LO, "rin": rins.tolist()}
for det in ("bucket", None):
    J0 = fisher_gauss(lo, cs * a1, [a1], S, det, 0.0, 0.0)[0, 0]
    N2["bucket" if det else "camera"] = [fisher_gauss(lo, cs * a1, [a1], S, det, r, 0.0)[0, 0] / J0
                                         for r in rins]
OUT["N2"] = N2
print(f"N2 done ({time.time() - t0:.0f} s)", flush=True)

# ----------------------------------------------------------------------------------------- N3
k = 2 * np.pi * n / wl["cars"]
pts_o, wV_o = sphere(0.15, 0.0, 0.025)
dV_o = 1.0
P_o = P_cars(fp.field(pts_o), fs.field(pts_o)) * wV_o               # resonant part, chi_R = e^{i psi}
xr, zr = np.arange(-2.0, 2.0 + 1e-9, 0.12), np.arange(-4.0, 4.0 + 1e-9, 0.06)
pts_b, _ = grid(xr, xr, zr)
wb = soft(pts_b[0], 2.0, 0.6) * soft(pts_b[1], 2.0, 0.6) * soft(pts_b[2], 4.0, 1.0)
P_b = P_cars(fp.field(pts_b), fs.field(pts_b)) * wb          # medium NRB, chi_NR = 1 (real)
dV_b = 0.12 * 0.12 * 0.06
grids = {"fwd": (fp.kdir_full, fp.dOmega_full), "epi": (UB, DB)}
aR = {g: signal_modes(P_o, pts_o, k, u, d, dV_o) for g, (u, d) in grids.items()}
aN = {g: signal_modes(P_b, pts_b, k, u, d, dV_b) for g, (u, d) in grids.items()}
aR4 = signal_modes(P_o, pts_o, k, U4, D4, dV_o)
psis = np.linspace(0, 2 * np.pi, 73)
qs = [0.0, 0.01, 0.1, 1.0]
N3 = {"psi_deg": np.degrees(psis).tolist(),
      "nrb_over_resonant_power_fwd": {}, "cases": {}}
# photon scale: 10 resonant photons collected forward at c = 1 (weak signal)
S = 10.0 / np.sum(np.abs(aR["fwd"]) ** 2)
K = 4 * S * np.sum(np.abs(aR4) ** 2)
for q in qs:
    N3["nrb_over_resonant_power_fwd"][str(q)] = float(q ** 2 * np.sum(np.abs(aN["fwd"]) ** 2) /
                                                      np.sum(np.abs(aR["fwd"]) ** 2))
    for g in ("fwd", "epi"):
        for sd in (0.0, 3.0):
            vals = []
            for psi in psis:
                ar = np.exp(1j * psi) * aR[g]
                J = fisher_gauss(q * aN[g], ar, [ar], S, "bucket", 0.0, sd)[0, 0]
                vals.append(J / K)
            N3["cases"][f"q={q}/{g}/sigma_d={sd}"] = vals
OUT["N3"] = N3
print(f"N3 done ({time.time() - t0:.0f} s)", flush=True)
json.dump(OUT, open(os.path.join(HERE, "results", "v5_noise.json"), "w"), indent=2)

# ----------------------------------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(14, 4.6))
cols = {"0.0": "#222222", "30.0": "#2f5d8a", "100.0": "#c0504d", "300.0": "#8064a2"}
for sd, c in cols.items():
    ax[0].semilogx(N_det, N1["direct"][sd], color=c, label=f"direct, σ$_d$ = {float(sd):.0f}")
ax[0].semilogx(N_det, N1["matched_ref_NLO=1e6"]["100.0"], color="#c0504d", ls="--",
               label="matched LO 10$^6$, σ$_d$ = 100")
ax[0].set_xlabel("detected epi-CSRS photons per sample (single detector)")
ax[0].set_ylabel("FI / QFI (concentration)")
ax[0].set_title("(a) epi-CSRS: assumed detector noise vs matched LO", fontsize=10)
ax[0].legend(fontsize=7, frameon=False, loc="lower right")
ax[0].set_ylim(0, 0.5)

ax[1].semilogx(rins, N2["bucket"], color="#2f5d8a", label="single photodiode")
ax[1].semilogx(rins, N2["camera"], color="#c0504d", ls="--", label="pupil camera (correlated RIN)")
ax[1].axvline(1 / np.sqrt(N_LO), color="0.5", lw=0.8, ls=":")
ax[1].text(1.2 / np.sqrt(N_LO), 0.85, "r = 1/√N$_{LO}$", fontsize=7, color="0.35")
ax[1].set_xlabel("relative intensity noise r (detection bandwidth), N$_{LO}$ = 10$^{10}$")
ax[1].set_ylabel("FI relative to the same detector without RIN")
ax[1].set_title("(b) forward SRL: laser intensity noise", fontsize=10)
ax[1].legend(fontsize=7, frameon=False)

pd = np.array(N3["psi_deg"])
for q, c in zip(qs, ["#222222", "#8fb3d9", "#2f5d8a", "#c0504d"]):
    ax[2].plot(pd, N3["cases"][f"q={q}/fwd/sigma_d=0.0"], color=c, label=f"fwd, χ$_{{NR}}$/|χ$_R$| = {q}")
    ax[2].plot(pd, N3["cases"][f"q={q}/fwd/sigma_d=3.0"], color=c, ls=":")
ax[2].plot(pd, N3["cases"]["q=1.0/epi/sigma_d=0.0"], color="#4f8a3a", label="epi, χ$_{NR}$/|χ$_R$| = 1")
ax[2].axvline(90, color="0.5", lw=0.8, ls=":")
ax[2].set_xlabel("imposed phase ψ of χ$_R$ at fixed |χ$_R$| (90° = resonance)")
ax[2].set_ylabel("FI / QFI (concentration)")
ax[2].set_title("(c) CARS in a medium with NRB, single detector\n(solid: shot noise only; dotted: σ$_d$ = 3 at 10 photons)", fontsize=9.5)
ax[2].legend(fontsize=7, frameon=True, framealpha=0.9, loc="lower left", bbox_to_anchor=(0.0, 0.08))
ax[2].set_xlim(0, 360)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "v5_noise.png"), dpi=300)
print("done", f"{time.time() - t0:.0f} s")
