# crs-fisher — vectorial Fisher information for coherent Raman scattering microscopy

Code and data for M. Lee, *Where the information goes in coherent Raman microscopy: a vectorial
Fisher-information analysis* (prepared for submission to Optics Express).

Vectorial (Richards–Wolf) focusing, isotropic χ⁽³⁾ sources for CARS, CSRS, SRG and SRL, far-field radiation
in forward and backward directions, reference-field (LO) detection, and classical / quantum Fisher information.
Pure Python + NumPy (Matplotlib for figures). MIT licence.

## Quick start

```
pip install -r requirements.txt
python3 tests/test_core.py      # sanity checks (focusing, optical theorem, noise model)
./run_all.sh                    # reproduces every figure and result file of the paper
```

## Paper figures → scripts

| Paper item | Script | Output | Runtime (1 core) |
| --- | --- | --- | --- |
| Fig. 2 bulk CSRS vs Stokes-ring edge | `v3c_ring_sweep.py` | `figures/v3c_ring_sweep.png`, `results/v3c_ring_sweep.json` | ~10 min |
| Fig. 3 FI/QFI for concentration | `v4_fisher.py` (NPUPIL=48) + `plot_v4.py` | `figures/v4_eta_c.png`, `results/v4_fisher.json` | ~1 min |
| Fig. 4 axial information (backward share; collected-field bounds) | same | `figures/v4_qfi_backshare.png` | — |
| Appendix: convergence checks | see `run_all.sh` (NPUPIL 32, H, DS_SCALE, STENCIL) | `results/v4_fisher_np32.json`, `results/chk_*.json` | ~5 min |
| Fig. 5 excess noise, NRB | `v5_noise.py` | `figures/v5_noise.png`, `results/v5_noise.json` | ~20 s |
| Appendix: focusing checks | `v1_focus.py` | `figures/v1_focus.png` | ~10 s |
| Appendix: direct-solver convergence (history) | `v2_direction.py`, `v3_convergence.py`, `v3b_bulk_fft.py` | `results/v2_*.json`, `results/v3_convergence.json` | legacy |

## Package layout

| Module | Content |
| --- | --- |
| `crs_sim/vecfocus.py` | Richards–Wolf focusing; linear, circular, radial, azimuthal, annular pupils (optional soft edges) |
| `crs_sim/nonlinear.py` | isotropic χ⁽³⁾ contraction; P⁽³⁾ for CARS, CSRS, SRG, SRL; signal wavelengths |
| `crs_sim/radiate.py` | far-field radiation of a sampled source (direct sum) |
| `crs_sim/bulkfft.py` | angular-spectrum (FFT) solver for extended samples |
| `crs_sim/fisher.py` | mode amplitudes, LO modes, Poisson and Gaussian (detector, correlated RIN) FI, QFI |

---

# Development notes (kept for transparency)


Python (numpy, scipy, matplotlib). Run from this folder: `python3 v1_focus.py`, `python3 v2_direction.py`
(`FAST=1 NPUPIL=36` for a quick, coarse run).

## Workflow and status

| Step | Content | Module | Status |
| --- | --- | --- | --- |
| 1 | Vectorial focus of pump and Stokes (Richards–Wolf; linear, circular, radial, azimuthal, annular pupils) | `crs_sim/vecfocus.py` | done, validated (v1) |
| 2 | χ⁽³⁾ source P⁽³⁾ for CARS, CSRS, SRG, SRL (isotropic tensor) | `crs_sim/nonlinear.py` | done; non-Kleinman index convention to be checked |
| 3 | Far-field radiation, forward/epi collection (homogeneous Green function) | `crs_sim/radiate.py` | done, validated (v2) |
| 3b | Angular-spectrum (FFT) solver for extended (bulk) samples | `crs_sim/bulkfft.py` | done, converged (v3c) |
| 4 | Detection with LO (SRS self-LO, external LO), pupil camera or single detector; shot, detector and correlated RIN noise; medium NRB | `crs_sim/fisher.py` (`fisher_camera`, `fisher_gauss`) | done (v4, v5) |
| 5 | FI matrix, CRLB, FI/QFI efficiency for (c, z0) | `crs_sim/fisher.py`, `v4_fisher.py` | done (v4) |
| 6 | QFI and FI/QFI efficiency | — | planned |
| 7 | Pupil optimization under a photodamage constraint | — | planned |

## Validation 1 — focusing (`v1_focus.py`)

| Check | Result | Expected |
| --- | --- | --- |
| Low NA (0.3, air), FWHM / (0.514 λ/NA) | 1.02 | ≈ 1 (Airy) |
| NA 1.2 water, x-pol FWHM x / y | 0.44 / 0.32 µm | elongated along the polarization |
| Radial pol, \|Ez\|² fraction on axis | 1.00 | 1 (transverse parts cancel) |
| Azimuthal pol, centre / peak | 0.00 | 0 (doughnut) |

## Validation 2 — forward vs epi (`v2_direction.py`)

Water, NA 1.2 excitation and collection on both sides; pump 0.79 µm, Stokes 1.03 µm (≈2950 cm⁻¹);
CARS at 0.641 µm, CSRS at 1.479 µm. Backward/forward collected power:

| Object / pupils / channel | coarse (FAST, 36²) | fine (48²) |
| --- | --- | --- |
| bulk / STD / CARS | 1.9e-11 | 1.9e-11 |
| bulk / STD / CSRS | 1.6e-6 | 1.6e-6 |
| bulk / RING / CARS | 2.2e-6 | 1.7e-6 |
| **bulk / RING / CSRS** | **3.3** | **2.1** |
| sphere r = 0.15 µm / STD / CARS | 0.091 | 0.091 |
| sphere / STD / CSRS | 0.70 | 0.70 |
| sphere / RING / CARS | 0.10 | 0.10 |
| sphere / RING / CSRS | 1.02 | 1.02 |

STD = x-pol pump and Stokes, full aperture. RING = circular pump in the central disc (ρ < 0.5) +
azimuthal Stokes ring (0.7 < ρ < 1).

Reading:
- Bulk CARS is forward only; a sub-wavelength object radiates in both directions (matches
  Cheng, Volkmer & Xie 2002).
- With the ring geometry, **bulk CSRS radiates more backward than forward (B/F ≈ 2–3)**, while bulk
  CARS stays forward. This is consistent with the epi-CSRS mechanism: a high-angle Stokes ring lowers
  the axial wavevector of the 2k_S − k_p driving term to near zero.

Caveats (v2): the bulk RING/CSRS value was not converged — **superseded by v3c below**.

## Convergence and the Stokes-ring edge (`v3_convergence.py`, `v3b_bulk_fft.py`, `v3c_ring_sweep.py`)

- The direct solver gave 2–3.6 for bulk RING/CSRS depending on lateral window and pupil sampling.
  Cause: a hard pupil edge exactly at the NA produces slowly decaying focal-field tails, and the
  backward signal turns out to come from exactly those edge angles. The direct sum also aliases at
  large radii when the pupil is sampled coarsely.
- `bulkfft.py` computes fields and far fields on one periodic FFT grid; all pupil edges are softened
  (EDGE = 0.02 in ρ) and the axial window is long (Lz = 12 µm, i.e. a 24 µm source; shorter windows add a spurious
  backward floor from the end faces). Revision 3: each beam normalized to a fixed axial energy flux, Σ|A|² k_z/k (revision 2 fixed the focal-plane ∫|E|², which misses the obliquity factor); checks at r_out = 0.97 and 0.99 (grid margin,
  Lx, Lz, voxel, edge width) are stored in `results/v3c_ring_sweep.json`.

**Result (v3c):** bulk CSRS backward/forward versus the outer NA of the Stokes ring
(pump circular, NA < 0.6; Stokes azimuthal ring from NA 0.84):

| outer NA of Stokes ring | 1.15 | 1.164 | 1.176 | 1.188 | 1.20 |
| --- | --- | --- | --- | --- | --- |
| B/F, n = 1.33 | 1.2e-5 | 2.8e-3 | 0.071 | 0.53 | 2.1 |
| B/F, water dispersion | 1.5e-3 | 0.034 | 0.30 | 1.5 | 4.7 |

Bulk CARS stays at ~1e-8 in the same geometry. Values below ~1e-5 are at the numerical floor.
**Backward CSRS from bulk requires Stokes light at the very edge of an NA 1.2 water pupil
(θ ≳ 61°); a few percent loss of NA (under-filling, aberration) removes it.** The dispersion model
(Daimon & Masumura Sellmeier) is extrapolated beyond 1.13 µm for the CSRS wavelength.

## Fisher information (`v4_fisher.py`, figures by `plot_v4.py`) — revision 3

Object: χ⁽³⁾ sphere (radius 0.15 or 0.5 µm) at z0 = 0.2 µm, sampled by `crs_sim.objects.sphere`
(grid exactly symmetric about the centre, partial-volume weights from 4³ sub-samples); parameters (c, z0);
d/dz0 by a fourth-order central difference (h = 5 nm). Self-test: extinction/scattering of a lossless
dipole agree to 1.6e-5. η_c = J_cc/K_cc; η_z = S(J)/S(K), S(M) = M_zz − M_zc²/M_cc (K over all 4π modes).
χ_R = i c for CARS and SRL, −i c for CSRS and SRG.

Result keys per case (`results/v4_fisher.json`):

| Key | Meaning |
| --- | --- |
| `fwd/camera`, `fwd/bucket`, `epi/...` | intensity readouts: direct detection (CARS, CSRS) or own-beam LO (SRL, SRG) |
| `fwd/qfi_collected`, `epi/qfi_collected` | bound for any measurement on the collected field: K_coll,cc/K_cc and S(K_coll)/S(K) (stable phase reference assumed); ideal heterodyne detection of both polarizations in every collected mode reaches exactly half. Also `weak_commutativity_r_im` (0: two-parameter bound jointly attainable) and `eta_z_phase_unknown` (axial information with amplitude and a common phase of the generated field unknown, relative to its 4π value) |
| `qfi_full` | `weak_commutativity_r_im` over 4π |
| `qfi_backward_share` | `c`; `z_additive` (‖v_B‖²/‖v‖², v = ∂z a − β ∂c a); `z_backward_only` = S(K_B)/S(K); `z_forward_only` |
| `fwd/camera_split`, `fwd/camera_stray_eta_c` | SRS camera η_c inside/outside the LO footprint; with incoherent stray light 1e-6, 1e-4, 1e-2 of the peak LO counts per pixel |
| `{fwd,epi}/extLOz/{camera,bucket}`, `.../extLOc/...` | homodyne test: one fixed reference ∝ collected part of the projected axial mode (or of the signal mode), designed at the nominal point, field norm 1e4 × collected signal norm. The generated field is treated as separately accessible (for forward SRS the transmitted carrier is not included) |
| `{fwd,epi}/extLOz/camera_phase` | the same with a fixed phase offset of ±0.001, ±0.01, ±0.1 rad |

Revision-3 results:
- η_c (forward camera, standard pupils, radius 0.15): CARS 0.660, CSRS 0.386, SRL 0.488, SRG 0.420;
  radius 0.5: CARS 0.973, SRL 0.924. Epi CARS 0.062 / 0.0027; epi CSRS 0.270 (standard), 0.342 / 0.411 (ring).
- SRL, ring pupils, radius 0.15: camera 0.591 = 0.180 inside + 0.411 outside the LO footprint; with stray
  light 1e-6 (≈19 photons/pixel at 1e10 LO photons, vs about 1.6e-5 signal photons in the brightest dark pixel): 0.180;
  bucket 0.180 (standard pupils: 0.480).
- Axial, c unknown: intensity readouts η_z < 0.008 (max 0.00755). Backward share of the axial QFI 0.22–0.92
  (additive vs backward-only ≤ 0.048). Collected-field bound: epi 0.12–0.74, forward 0.009–0.68; epi larger in
  14/16. Homodyne test reaches the forward bound within 5 % in 11/16, the epi bound in 1/16, and is sensitive
  to mrad phase offsets (e.g. STD r 0.15 CSRS epi: 0.022 at 0, 0.68 at +1 mrad, 0.013 at +10 mrad).
- Weak commutativity |r_im|: epi 0.95–1.00, forward 0.01–0.98, 4π 0.05–0.89 → the two-parameter QFI matrix is
  not jointly attainable; S(K_coll) is the local limit for z alone. With a common phase of the generated field also
  unknown: epi 0.001–0.045, forward 0.017–0.26 of the 4π value; epi larger only for ring CSRS (2/16).
- Operating point: epi bound > forward bound in 14/16 at z0 = 0.2 µm, 13/16 at z0 = 0, 14/16 at z0 = 0.4 µm
  (`chk_z0_0.json`, `chk_z0_04.json`).
- Convergence, maximum absolute changes over all 16 cases (stencil order is stored in `meta.stencil`):

  | Check | axial bounds | η_c | shares | homodyne, design phase | homodyne, phase offsets |
  | --- | --- | --- | --- | --- | --- |
  | h 5 → 2.5 nm | 2.4e-6 | — | 2.1e-6 | 6.2e-5 | 3.8e-4 |
  | voxel × 0.8 | 0.0104 | 0.0013 | 0.0102 | 0.0080 | 0.0133 |
  | voxel × 0.6 (small spheres) | 0.0018 | 0.0027 | 0.0025 | 0.0025 | 0.0109 |
  | NPUPIL 32 vs 48 | 0.0087 | 0.0124 | 0.0071 (z), 0.0105 (c) | 0.0235 | 0.0238 |
  | second-order stencil | 0.0009 | — | 0.00085 | 0.0328 | 0.1214 |

Caveats: homogeneous medium, isotropic χ⁽³⁾ with equal coefficients, single focus position, relative photon
numbers. The two-parameter collected-field bound need not be attainable; the holographic camera is.

## Excess noise and NRB (`v5_noise.py`) — revision 3

Gaussian FI with covariance fixed at the operating point, J = dμᵀ C⁻¹ dμ,
C = diag(μ + σ_d²) + r² μ_LO μ_LOᵀ. Likelihood check (`exact_fi_mu`, single detector, no RIN): agrees with
the exact Poisson + Gaussian FI to 0.054 % at μ = 10–5000, σ_d = 30, 100 (0.59 % at μ = 10, σ_d = 3, stored as `sd=3.0/mu=10.0`).
Keys: `N1.direct` = direct detection with detector noise; `N1.matched_ref_NLO=1e6` = an in-phase reference
matched to the signal-amplitude mode, read by a single detector (not the dual-quadrature benchmark of Fig. 4).

| Study | Setting | Result |
| --- | --- | --- |
| N1 epi-CSRS, detector noise | ring pupils, radius 0.5 µm at focus; epi limit 0.405 | σ_d = 30: 0.213 / 0.343 / 0.372 at 1e3 / 5e3 / 1e4 photons; σ_d = 100: 0.037 / 0.135 / 0.203; σ_d = 300: 0.004 / 0.021 / 0.041. Reference matched to the signal mode (1e6 photons, σ_d = 100): 0.40 |
| N2 SRL, RIN | standard pupils, radius 0.15 µm at z0 0.2, N_LO = 1e10 | FI halves at r ≈ 1e-5; camera 1.6 % at r = 1e-3 |
| N3 CARS with medium NRB | standard pupils, radius 0.15 µm at focus | χ_NR/\|χ_R\| = 1: NRB/resonant forward power 49.6; at 90° η 0.013 (vs 0.660, factor 51); epi 0.061 (shot noise only) |

Noise levels in N1 are assumed values, not an instrument model.
