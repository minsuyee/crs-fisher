"""crs_sim: vectorial focusing, chi(3) sources and radiation for CRS Fisher-information studies."""
from .vecfocus import (Focus, grid, pupil_linear, pupil_circular, pupil_radial, pupil_azimuthal)
from .nonlinear import (P_cars, P_csrs, P_srg, P_srl, contract, iso_coeffs, wavelengths)
from .radiate import directions, far_field, collected_power
from .fisher import signal_modes, lo_modes, fisher_camera, fisher_gauss, qfi, crlb
from .objects import sphere
