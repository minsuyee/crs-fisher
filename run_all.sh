#!/usr/bin/env bash
# Reproduce all figures and result files of the paper (single CPU core: about 15-25 min in total).
set -euo pipefail
cd "$(dirname "$0")"
python3 tests/test_core.py                 # ~10 s   sanity checks
python3 v1_focus.py                        # ~10 s   validation of focal fields (Appendix)
NPUPIL=48 python3 v4_fisher.py             # ~1 min  Fisher information, Figs. 3-4
# convergence checks (Appendix), ~5 min
NPUPIL=32 OUTNAME=v4_fisher_np32.json python3 v4_fisher.py
NPUPIL=48 H=0.0025 OUTNAME=chk_h0025.json python3 v4_fisher.py
NPUPIL=48 DS_SCALE=0.8 OUTNAME=chk_ds08.json python3 v4_fisher.py
NPUPIL=48 DS_SCALE=0.6 ONLY="STD/R=0.15,RING/R=0.15" OUTNAME=chk_ds06.json python3 v4_fisher.py
NPUPIL=48 STENCIL=2 OUTNAME=chk_stencil2.json python3 v4_fisher.py
NPUPIL=48 Z0=0.0 OUTNAME=chk_z0_0.json python3 v4_fisher.py
NPUPIL=48 Z0=0.4 OUTNAME=chk_z0_04.json python3 v4_fisher.py
python3 plot_v4.py
python3 v5_noise.py                        # ~20 s   excess noise and NRB, Fig. 5
python3 v3c_ring_sweep.py                  # ~10 min bulk CSRS vs Stokes-ring edge, Fig. 2 (--plot-only to redraw)
echo "All figures written to figures/, numbers to results/."
