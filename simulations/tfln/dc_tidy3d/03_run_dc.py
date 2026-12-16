"""STEP 3 (Tidy3D cloud, needs `tidy3d configure --apikey=...`): run the coupler for every length.
Port-1 launch is enough (the cell is mirror-symmetric); add --both to also launch from port 2.
   python 03_run_dc.py --estimate     # upload and print the cost, run nothing
   python 03_run_dc.py                # run all lengths in parallel, save dc_data/*.npz
   python 03_run_dc.py --both         # also port-2 launches (verification run)"""
import os, sys
import numpy as np
import tidy3d.web as web
import config as cfg, dc_cell

os.makedirs("dc_data", exist_ok=True)
both = "--both" in sys.argv
sims = {}
for L in cfg.LENGTHS:
    for launch in ((1, 2) if both else (1,)):
        sims[f"g{cfg.GAP:.2f}_L{L:.1f}_p{launch}"] = dc_cell.build(cfg.GAP, L, launch)
batch = web.Batch(simulations=sims, verbose=True)
if "--estimate" in sys.argv:
    print("Estimated cost (FlexCredits):", batch.estimate_cost())
    sys.exit()
data = batch.run(path_dir="dc_data")

res = {}
for name, sd in data.items():
    tag, launch = name.rsplit("_p", 1)
    r = res.setdefault(tag, {})
    for k in (1, 2, 3, 4):
        mon = f"r{k}" if k == int(launch) else f"p{k}"      # S11 / S22 from the monitor behind the source
        amps = sd[mon].amps.sel(mode_index=0, direction="+" if k >= 3 else "-")
        f = np.array(amps.f.values)
        order = np.argsort(299792458.0 / f)                  # ascending wavelength
        r["wl_um"] = 299792458.0 / f[order] * 1e6
        r[f"S{k}{launch}"] = np.array(amps.values)[order]
for tag, r in res.items():
    np.savez(f"dc_data/{tag}.npz", **r)
    print("saved", f"dc_data/{tag}.npz", sorted(r))
