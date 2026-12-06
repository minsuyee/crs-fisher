"""Figures for v4_fisher results: results/v4_fisher.json -> figures/v4_eta_c.png, v4_qfi_backshare.png"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
D = json.load(open(os.path.join(HERE, "results", "v4_fisher.json")))
R = D["results"]
CH = ["CARS", "CSRS", "SRL", "SRG"]
CFG = [("STD/R=0.15", "standard pupils, r = 0.15 µm"), ("STD/R=0.5", "standard pupils, r = 0.5 µm"),
       ("RING/R=0.15", "ring pupils, r = 0.15 µm"), ("RING/R=0.5", "ring pupils, r = 0.5 µm")]
DET = [("fwd/camera", "forward, pupil camera", "#2f5d8a"),
       ("fwd/bucket", "forward, single detector", "#8fb3d9"),
       ("epi/camera", "epi, pupil camera (no SRS value: transmitted-LO readout is forward only)", "#c0504d")]

fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
w = 0.26
for ax, (key, title) in zip(axes.ravel(), CFG):
    for j, (dk, dlab, col) in enumerate(DET):
        vals = [R[key][c].get(dk, {}).get("eta_c", np.nan) for c in CH]
        ax.bar(np.arange(4) + (j - 1) * w, vals, w, color=col, label=dlab)
    ax.set_xticks(range(4))
    ax.set_xticklabels(CH)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", lw=0.4, alpha=0.5)
for ax in axes[:, 0]:
    ax.set_ylabel("FI / QFI for concentration")
axes[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
fig.suptitle("Concentration information retained by each detector (FI / QFI; NA 1.2, water)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "v4_eta_c.png"), dpi=300)

# ---------------------------------------------------------------- Fig. 4: axial information
fig, axs = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
labels, c_add, z_add, z_bonly, best_int, bnd_f, bnd_e = [], [], [], [], [], [], []
for key, _ in CFG:
    for c in CH:
        r = R[key][c]
        labels.append(f"{c}\n{key.replace('/R=', ' r=')}")
        s = r["qfi_backward_share"]
        c_add.append(s["c"]); z_add.append(s["z_additive"]); z_bonly.append(s["z_backward_only"])
        best_int.append(max(v["eta_z"] for g, v in r.items()
                            if isinstance(v, dict) and "eta_z" in v and "/ext" not in g
                            and "qfi_collected" not in g))
        bnd_f.append(r["fwd/qfi_collected"]["eta_z"]); bnd_e.append(r["epi/qfi_collected"]["eta_z"])
x = np.arange(len(labels))
ax = axs[0]
ax.bar(x - 0.2, c_add, 0.4, color="#8fb3d9", label="concentration c")
ax.bar(x + 0.2, z_add, 0.4, color="#c0504d", label="axial z$_0$, c unknown (additive share)")
ax.plot(x + 0.2, z_bonly, "k_", ms=12, mew=1.5, label="axial z$_0$: backward hemisphere alone")
ax.set_ylim(0, 1.2); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.axhline(0.5, color="k", lw=0.5, ls=":")
ax.set_ylabel("backward share of QFI")
ax.set_title("(a) Where the quantum Fisher information is carried (object at z$_0$ = "
             f"{D['meta']['z0']} µm)", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper left")
ax = axs[1]
ax.bar(x - 0.27, best_int, 0.27, color="#999999", label="best intensity readout (camera or single detector)")
ax.bar(x, bnd_f, 0.27, color="#2f5d8a", label="forward: bound for the collected field (stable phase reference)")
ax.bar(x + 0.27, bnd_e, 0.27, color="#c0504d", label="epi: bound for the collected field (stable phase reference)")
ax.plot(x, np.array(bnd_f) / 2, "_", color="white", ms=7, mew=1.6)
ax.plot(x + 0.27, np.array(bnd_e) / 2, "_", color="white", ms=7, mew=1.6)
ax.plot([], [], "_", color="k", ms=7, mew=1.6, label="white mark: ideal heterodyne, both polarizations (half the bound)")
ax.set_ylim(0, 1.0)
ax.set_ylabel("η$_z$ (axial, c unknown)")
ax.set_title("(b) Axial information available to forward and epi collection (NA 1.2)", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.5)
for xb in (3.5, 7.5, 11.5):
    for a_ in axs:
        a_.axvline(xb, color="0.7", lw=0.6)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "v4_qfi_backshare.png"), dpi=300)
print("saved")
