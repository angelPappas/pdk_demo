"""Step 1 (Tidy3D, local mode solver, no cloud needed): even/odd supermodes of the coupled
section vs gap. dn = n_even - n_odd, kappa^2(L) = sin^2(pi dn L / lambda) for the straight part."""
import numpy as np, pandas as pd
import tidy3d as td
from tidy3d.plugins.mode import ModeSolver
from t3d_common import *

GAPS = np.round(np.arange(0.30, 0.71, 0.05), 3)
WLS = [1.50, 1.55, 1.60]


def supermodes(gap, wl):
    structs, _ = dc_structures(gap, 40.0, 4.0, 21.0, 3.0, wl_um=1.55)   # x=0 lies in the coupled part
    y_half, z0, z1 = 6.0, -2.5, FILM_T + CLAD_T + 1.0
    sim = td.Simulation(
        size=(8, 2 * y_half, z1 - z0), center=(0, 0, (z0 + z1) / 2), structures=structs,
        grid_spec=td.GridSpec.auto(wavelength=wl, min_steps_per_wvl=30),
        run_time=1e-12, medium=SIO2,
        boundary_spec=td.BoundarySpec.all_sides(td.PML()))
    plane = td.Box(center=(0, 0, (z0 + z1) / 2), size=(0, 2 * y_half, z1 - z0))
    ms = ModeSolver(simulation=sim, plane=plane, freqs=[td.C_0 / wl],
                    mode_spec=td.ModeSpec(num_modes=6, target_neff=2.05))
    d = ms.solve()
    neff = np.real(d.n_eff.values[0])
    te = d.pol_fraction.te.values[0]
    return neff, te


rows = []
for gap in GAPS:
    for wl in WLS:
        neff, te = supermodes(gap, wl)
        order = np.argsort(-neff)
        te_modes = [i for i in order if te[i] > 0.7][:2]
        ne_, no_ = neff[te_modes[0]], neff[te_modes[1]]
        rows.append(dict(gap_um=gap, wl_um=wl, n_even=ne_, n_odd=no_, dn=ne_ - no_,
                         te_even=te[te_modes[0]], te_odd=te[te_modes[1]]))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv("supermodes_t3d.csv", index=False)
