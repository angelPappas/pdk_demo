# TFLN racetrack coupler: Tidy3D simulation (symmetric cell, 4 S-bends)

Only the directional-coupler cell is simulated here. The 4 x 90-degree bends and the straight_ydir
come from the PDK library; they enter through the loss budget in config.py and later in INTERCONNECT.

Run from this folder, in order:

1. `python 01_check_setup.py 5.0`      offline: builds the cell, cell count, layout.png, checks the port mode is TE
2. `python 02_supermodes.py`           optional, offline (about 15 min): even/odd supermodes vs gap (result already in supermodes_t3d.csv)
3. `python 03_run_dc.py --estimate`    cloud: prints the cost, runs nothing  (needs: tidy3d configure --apikey=...)
   `python 03_run_dc.py`              cloud: runs every length in config.LENGTHS (port-1 launch), saves dc_data/*.npz
4. `python 04_analyze.py`              offline: table, critical-coupling length, plots, Touchstone .s4p per length
5. set LENGTHS = [L_opt] in config.py, `python 03_run_dc.py --both`, `python 04_analyze.py` for the verification run and the final .s4p

Before step 3, check BEND_DB in config.py (0.14 dB per 90-degree bend looks high): it sets the coupling target.
`test_make_fake_data.py` writes synthetic data so step 4 can be tried without the cloud (delete dc_data afterwards).
