"""
Steps 4-5 -- detection, Fisher information and Cramer-Rao bounds for a small chi(3) object.

Object: sphere of radius R centred at (0, 0, z0), z0 = Z0 (default 0.2 um) in water, sampled by
crs_sim.objects.sphere (symmetric grid, partial volumes); parameters theta = (c, z0), where c is the real
Raman amplitude (chi_R = i c on resonance for CARS and SRL; CSRS and SRG use the conjugate, -i c) and z0
the axial position (fourth-order central difference).
Intensity readouts: forward or epi, NA 1.2; a pupil camera (every far-field direction is a pixel,
polarization-insensitive) or a single detector. CARS and CSRS: direct detection (no NRB here);
SRL and SRG: the transmitted pump / Stokes is the reference (forward only).

Reported efficiencies (1 = quantum limit of the full 4 pi field):
  eta_c = J_cc / K_cc                                    (c alone, position known)
  eta_z = (J_zz - J_zc^2/J_cc) / (K_zz - K_zc^2/K_cc)    (z0 with c unknown)
  qfi_collected: the same with J -> K over the collected modes (bound for the collected field; a
                 polarization-resolved holographic camera reaches exactly half of it)
  qfi_backward_share: how the QFI is distributed between the hemispheres
  extLOz / extLOc: homodyne test with one fixed reference designed at the nominal point

Self-test first: a lossless point dipole (Im 1/alpha = -k^3/6pi) must give extinction = scattering,
which checks the relative normalization of LO and signal modes.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from crs_sim import (sphere, Focus, grid, pupil_linear, pupil_circular, pupil_azimuthal, P_cars, P_csrs,
                     P_srl, P_srg, wavelengths, directions, signal_modes, lo_modes,
                     fisher_camera, fisher_gauss, qfi)

HERE = os.path.dirname(__file__)
n, NA = 1.33, 1.2
lam_p, lam_s = 0.79, 1.03
wl = wavelengths(lam_p, lam_s)
alpha = np.arcsin(NA / n)
NT = int(os.environ.get("NPUPIL", 40))
PUPILS = {"STD": (pupil_linear(0.0), pupil_linear(0.0)),
          "RING": (pupil_circular(+1, 0.0, 0.5), pupil_azimuthal(0.7, 1.0))}


def hemisphere_grids():
    uf, df = directions(np.pi / 2 - 1e-6, 2 * NT, NT, False)
    ub, db = directions(np.pi / 2 - 1e-6, 2 * NT, NT, True)
    return np.hstack([uf, ub]), np.hstack([df, db])


U4, D4 = hemisphere_grids()
UB, DB = directions(alpha, NT, NT, True)
Z0 = float(os.environ.get("Z0", 0.2))   # working point (um from focus); z0 = 0 is a symmetric point


# ------------------------------------------------------------------ self-test of normalization
def self_test():
    fp = Focus(lam_p, n, NA, pupil_linear(0.0), NT, NT)
    k = fp.k
    E0 = fp.field(np.zeros((3, 1)))
    a_inv = -1j * k ** 3 / (6 * np.pi) + 0.37          # lossless: Im(1/alpha) = -k^3/6pi
    p = (1 / a_inv) * E0
    lo = lo_modes(fp)
    sig_f = signal_modes(p, np.zeros((3, 1)), k, fp.kdir_full, fp.dOmega_full, 1.0)
    ext = -2 * np.real(np.sum(np.conj(lo) * sig_f))
    sca = np.sum(np.abs(signal_modes(p, np.zeros((3, 1)), k, U4, D4, 1.0)) ** 2)
    return ext, sca


ext, sca = self_test()
print(f"self-test: extinction / scattering = {ext / sca:.4f}  (should be 1)")


# ------------------------------------------------------------------ object
def r_im(a, d):
    """Im<a,d> / sqrt(|a|^2 |d|^2 - Re<a,d>^2): 0 if the two-parameter QFI bound is jointly attainable
    (weak commutativity), |r| -> 1 for strongly incompatible parameters."""
    ip = np.sum(np.conj(a) * d)
    return float(ip.imag / np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(d) ** 2) - ip.real ** 2))


def phase_free(a, d):
    """Axial QFI with both the real amplitude and a common phase of the generated field unknown
    (projection of d_z off the complex span of a): 4(|d|^2 - |<a,d>|^2/|a|^2)."""
    ip = np.sum(np.conj(a) * d)
    return float(4 * (np.sum(np.abs(d) ** 2) - abs(ip) ** 2 / np.sum(np.abs(a) ** 2)))


def schur(M):
    """FI for the 2nd parameter when the 1st is unknown: M_zz - M_zc^2 / M_cc."""
    return M[1, 1] - M[0, 1] * M[1, 0] / M[0, 0]


H_STEP = float(os.environ.get("H", 0.005))            # finite-difference step for z0 (um)
DS_SCALE = float(os.environ.get("DS_SCALE", 1.0))    # voxel-size multiplier (convergence check)
STENCIL = int(os.environ.get("STENCIL", 4))          # 4: fourth-order central difference (default); 2: second-order


def run_case(pname, R, z0, h=None):
    h = H_STEP if h is None else h
    pp, ps = PUPILS[pname]
    fp = Focus(lam_p, n, NA, pp, NT, NT)
    fs = Focus(lam_s, n, NA, ps, NT, NT)
    ds = (0.025 if R <= 0.2 else 0.05) * DS_SCALE
    shells = {s: sphere(R, z0 + s * h, ds) for s in (-2, -1, 0, 1, 2)}   # 4th-order stencil for d/dz0
    fields = {s: (fp.field(p), fs.field(p)) for s, (p, _) in shells.items()}
    nb = U4.shape[1] // 2                               # second half of U4 = backward hemisphere
    out = {}
    # chi_R = i c on resonance for the pump-Stokes beat; CSRS and SRG see the conjugate (-i c).
    # The sign does not change any direct-detection or own-beam-LO result reported here.
    specs = [("CARS", P_cars, wl["cars"], None, +1), ("CSRS", P_csrs, wl["csrs"], None, -1),
             ("SRL", P_srl, lam_p, fp, +1), ("SRG", P_srg, lam_s, fs, -1)]
    for ch, Pf, lam_sig, lo_focus, sgn in specs:
        k = 2 * np.pi * n / lam_sig
        chi = 1j * sgn

        def modes(u, d):
            res = {}
            for s, (pts, wV) in shells.items():
                Ep, Es = fields[s]
                res[s] = signal_modes(chi * Pf(Ep, Es) * wV, pts, k, u, d, 1.0)
            if STENCIL == 2:
                return res[0], (res[1] - res[-1]) / (2 * h)
            return res[0], (8 * (res[1] - res[-1]) - (res[2] - res[-2])) / (12 * h)

        a4, dz4 = modes(U4, D4)
        rec = {}
        pf4 = phase_free(a4, dz4)
        rec["qfi_full"] = dict(weak_commutativity_r_im=r_im(a4, dz4))
        K = qfi([a4, dz4])
        Kb = qfi([a4[:, nb:], dz4[:, nb:]])
        Kf = qfi([a4[:, :nb], dz4[:, :nb]])
        # (1) additive decomposition: project d_z on the part orthogonal to d_c over all 4 pi modes
        beta = np.real(np.sum(np.conj(a4) * dz4)) / np.sum(np.abs(a4) ** 2)
        v = dz4 - beta * a4
        vv = np.sum(np.abs(v) ** 2)
        rec["qfi_backward_share"] = dict(
            c=float(Kb[0, 0] / K[0, 0]),                       # additive for c (d_c is the only mode)
            z_additive=float(np.sum(np.abs(v[:, nb:]) ** 2) / vv),
            z_backward_only=float(schur(Kb) / schur(K)),        # retained with backward data alone
            z_forward_only=float(schur(Kf) / schur(K)))
        geoms = {"fwd": (fp.kdir_full, fp.dOmega_full), "epi": (UB, DB)}
        for gname, (u, d) in geoms.items():
            a1, dz1 = modes(u, d)
            vc = dz1 - beta * a1                                # c-orthogonal axial mode, collected part
            rec[f"{gname}/collected_share_z_additive"] = float(np.sum(np.abs(vc) ** 2) / vv)
            # quantum bound for ANY measurement on the collected modes (c estimated jointly):
            Kcol = qfi([a1, dz1])
            rec[f"{gname}/qfi_collected"] = dict(eta_c=float(Kcol[0, 0] / K[0, 0]),
                                                 eta_z=float(schur(Kcol) / schur(K)),
                                                 weak_commutativity_r_im=r_im(a1, dz1),
                                                 eta_z_phase_unknown=float(phase_free(a1, dz1) / pf4))
            # ---- own-beam LO (SRS, forward only) or direct detection
            if lo_focus is not None and gname == "fwd":
                lo = lo_modes(lo_focus)
                cs = 1e-6 * np.abs(lo).max() / max(np.abs(a1).max(), 1e-300)
            elif lo_focus is None:
                lo, cs = np.zeros_like(a1), 1.0
            else:
                lo = None
            if lo is not None:
                a0, da = cs * a1, [a1, cs * dz1]
                Kc = qfi([a4, cs * dz4])
                for det in ("camera", "bucket"):
                    J = fisher_camera(lo, a0, da, "bucket" if det == "bucket" else None)
                    rec[f"{gname}/{det}"] = dict(eta_c=float(J[0, 0] / Kc[0, 0]),
                                                 eta_z=float(max(schur(J), 0.0) / schur(Kc)))
                # SRS: split camera FI inside / outside the LO footprint, and add stray light
                if lo_focus is not None:
                    muLO = np.sum(np.abs(lo) ** 2, 0)
                    inside = muLO > 1e-3 * muLO.max()
                    tot = lo + a0
                    mu = np.sum(np.abs(tot) ** 2, 0)
                    dmu = 2 * np.real(np.sum(np.conj(tot) * a1, 0))
                    fi_px = np.where(mu > 0, dmu ** 2 / np.where(mu > 0, mu, 1), 0)
                    rec[f"{gname}/camera_split"] = dict(inside=float(fi_px[inside].sum() / Kc[0, 0]),
                                                        outside=float(fi_px[~inside].sum() / Kc[0, 0]))
                    S = 1e10 / muLO.sum()                       # 1e10 LO photons per sample
                    strays = {}
                    for eps in (1e-6, 1e-4, 1e-2):
                        b = eps * S * muLO.max()                # incoherent stray photons per pixel
                        Jg = fisher_gauss(lo, a0, da, S, None, 0.0, np.sqrt(b))
                        strays[str(eps)] = float(Jg[0, 0] / (S * Kc[0, 0]))
                    rec[f"{gname}/camera_stray_eta_c"] = strays
            # ---- external reference (any channel, either side): LO matched to the c-orthogonal axial
            #      mode, or to the concentration mode; strong LO, pupil camera and bucket
            for lname, mode in (("LOz", vc), ("LOc", a1)):
                L = 1e4 * np.sqrt(np.sum(np.abs(a1) ** 2))
                loe = L * mode / np.sqrt(np.sum(np.abs(mode) ** 2))
                Kc = qfi([a4, dz4])
                for det in ("camera", "bucket"):
                    J = fisher_camera(loe, a1, [a1, dz1], "bucket" if det == "bucket" else None)
                    rec[f"{gname}/ext{lname}/{det}"] = dict(eta_c=float(J[0, 0] / Kc[0, 0]),
                                                           eta_z=float(max(schur(J), 0.0) / schur(Kc)))
                if lname == "LOz":                              # sensitivity to a fixed LO phase offset
                    rec[f"{gname}/extLOz/camera_phase"] = {
                        str(ph): float(max(schur(fisher_camera(loe * np.exp(1j * ph), a1, [a1, dz1])), 0.0)
                                       / schur(Kc)) for ph in (-0.1, -0.01, -0.001, 0.001, 0.01, 0.1)}
        out[ch] = rec
    return out


results = {}
t0 = time.time()
ONLY = os.environ.get("ONLY")                       # e.g. "STD/R=0.15" for a single convergence case
for pname in PUPILS:
    for R in (0.15, 0.5):
        key = f"{pname}/R={R}"
        if ONLY and key not in ONLY.split(","):
            continue
        results[key] = run_case(pname, R, Z0)
        print(f"{key}  ({time.time() - t0:.0f} s)", flush=True)
        for ch, rec in results[key].items():
            sh = rec["qfi_backward_share"]
            print(f"   {ch:5s} back-share c {sh['c']:.2f} z(add) {sh['z_additive']:.2f} "
                  f"z(back-only) {sh['z_backward_only']:.2f} | epi LOz camera eta_z "
                  f"{rec['epi/extLOz/camera']['eta_z']:.3f}")

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(dict(self_test=dict(extinction=float(ext), scattering=float(sca)),
               meta=dict(n=n, NA=NA, lam_p=lam_p, lam_s=lam_s, npupil=NT, z0=Z0, h=H_STEP, ds_scale=DS_SCALE, stencil=STENCIL), results=results),
          open(os.path.join(HERE, "results", os.environ.get("OUTNAME", "v4_fisher.json")), "w"), indent=2)

print("done", f"{time.time() - t0:.0f} s  -- run plot_v4.py for figures")
