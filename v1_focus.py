"""
Validation 1 -- Richards--Wolf focusing.

Checks
  (a) low-NA scalar limit: FWHM of |E|^2 ~ 0.514 lam/NA (Airy)
  (b) high NA, x-polarization: focal spot elongated along x
  (c) radial polarization at high NA: strong longitudinal Ez on axis
  (d) azimuthal polarization: zero intensity on axis (doughnut)
Outputs: figures/v1_focus.png and printed numbers.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from crs_sim import Focus, pupil_linear, pupil_radial, pupil_azimuthal

OUT = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT, exist_ok=True)


def fwhm(x, y):
    y = y / y.max()
    above = np.where(y >= 0.5)[0]
    i0, i1 = above[0], above[-1]
    xl = np.interp(0.5, [y[i0 - 1], y[i0]], [x[i0 - 1], x[i0]])
    xr = np.interp(0.5, [y[i1 + 1], y[i1]], [x[i1 + 1], x[i1]])
    return xr - xl


def line(f, axis, L, n=401):
    s = np.linspace(-L, L, n)
    pts = np.zeros((3, n))
    pts[axis] = s
    E = f.field(pts)
    return s, E


lam = 0.8
res = {}

# (a) scalar limit
f = Focus(lam, 1.0, 0.3, pupil_linear(0.0))
s, E = line(f, 0, 3.0)
res["a_fwhm_x_over_airy"] = fwhm(s, np.sum(abs(E) ** 2, 0)) / (0.514 * lam / 0.3)

# (b) high NA x-pol in water
f = Focus(lam, 1.33, 1.2, pupil_linear(0.0))
sx, Ex = line(f, 0, 1.0)
sy, Ey = line(f, 1, 1.0)
res["b_fwhm_x_um"] = fwhm(sx, np.sum(abs(Ex) ** 2, 0))
res["b_fwhm_y_um"] = fwhm(sy, np.sum(abs(Ey) ** 2, 0))

# (c) radial
fr = Focus(lam, 1.33, 1.2, pupil_radial())
E0 = fr.field(np.zeros((3, 1)))[:, 0]
res["c_radial_Ez_fraction_on_axis"] = abs(E0[2]) ** 2 / np.sum(abs(E0) ** 2)

# (d) azimuthal
fa = Focus(lam, 1.33, 1.2, pupil_azimuthal())
sa, Ea = line(fa, 0, 1.0)
Ia = np.sum(abs(Ea) ** 2, 0)
res["d_azimuthal_center_over_peak"] = Ia[len(Ia) // 2] / Ia.max()

for k, v in res.items():
    print(f"{k:36s} {v:.4f}")

# figure: focal-plane intensity maps
xs = np.linspace(-1.0, 1.0, 121)
X, Y = np.meshgrid(xs, xs, indexing="ij")
pts = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
fig, ax = plt.subplots(1, 4, figsize=(13, 3.3))
panels = [("x-pol |E|$^2$", f, None), ("radial |E|$^2$", fr, None),
          ("radial |E$_z$|$^2$", fr, 2), ("azimuthal |E|$^2$", fa, None)]
for a, (title, ff, comp) in zip(ax, panels):
    E = ff.field(pts)
    I = abs(E[comp]) ** 2 if comp is not None else np.sum(abs(E) ** 2, 0)
    a.imshow(I.reshape(X.shape).T, extent=[-1, 1, -1, 1], origin="lower", cmap="magma")
    a.set_title(title, fontsize=10)
    a.set_xlabel("x (µm)")
ax[0].set_ylabel("y (µm)")
fig.suptitle("Focal-plane intensity, λ = 0.8 µm, NA 1.2 water", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "v1_focus.png"), dpi=300)
print("saved", os.path.join(OUT, "v1_focus.png"))
