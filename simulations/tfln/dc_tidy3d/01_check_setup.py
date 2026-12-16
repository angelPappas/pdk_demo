"""STEP 1 (offline, no API key): build the cell, validate it, count cells, plot the layout,
and check that the port mode is clean TE.   usage: python 01_check_setup.py [LENGTH_um]"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import tidy3d as td
from tidy3d.plugins.mode import ModeSolver
import config as cfg, dc_cell
from t3d_common import FILM_T

L = float(sys.argv[1]) if len(sys.argv) > 1 else cfg.LENGTHS[1]
sim = dc_cell.build(cfg.GAP, L, 1)
print(f"gap {cfg.GAP} um, L {L} um: {sim.num_cells/1e6:.0f} M cells, {sim.num_time_steps} time steps")
src = sim.sources[0]
d = ModeSolver(simulation=sim, plane=td.Box(center=src.center, size=src.size), freqs=[td.C_0 / 1.55],
               mode_spec=td.ModeSpec(num_modes=4, target_neff=1.95)).solve()
neff, te = np.real(d.n_eff.values[0]), d.pol_fraction.te.values[0]
print("port-plane modes: neff", neff.round(4), " TE fraction", te.round(3))
ok = np.any(te > 0.9)
print("TE0 found with TE fraction > 0.9:", ok, "(if False, refine MESH_DY / MESH_DZ in config.py)")
fig, ax = plt.subplots(2, 1, figsize=(12, 7))
sim.plot(z=FILM_T * 0.5, ax=ax[0]); sim.plot(x=0, ax=ax[1])
fig.savefig("layout.png", dpi=120, bbox_inches="tight")
print("wrote layout.png")
