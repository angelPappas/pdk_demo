# SiN PDK (928 nm)

Goal: replicate the 12-mode photonic processor of Quandela's Ascella platform (Maring et al., *Nature Photonics* 2024; chip possibly by QuiX, de Goede et al., arXiv:2204.05768): a folded 12×12 Clements mesh in TriPleX-like SiN, 126 thermo-optic phase shifters, 16 × 22 mm.

| Paper (Ascella / Possibly QuiX processor) | This PDK (`gds/sin_mesh12_folded.gds`) |
|---|---|
| <img src="../../docs/paper_circuit.png" width="520"> | <img src="../../gds/sin_mesh12_folded_electrical.png" width="420"> |

## Layer stack and cross-section

<img src="../../docs/sin_cross_sections.png" width="720">

| Layer | Thickness | Why |
|---|---|---|
| Si substrate | – | heat sink |
| SiO2 bottom oxide | 8 µm | ≥ 3 µm stops substrate leakage; thicker lowers heater power |
| SiN / SiO2 / SiN | 65 / 250 / 65 nm | double stripe of the reference chip: low loss, large mode |
| SiO2 top cladding | 5 µm | heater close enough for low power, far enough to absorb nothing (≥ 2 µm) |
| Pt heater | 150 nm | as in the QuiX chips |

**Waveguide `wg`:** 1.0 µm wide (single-mode TE; TE1 cut-off at 1.13 µm), n_eff 1.512, n_g 1.655, loss 0.2 dB/cm (assumed). Euler bends, 110 µm footprint, local radius ≥ 75 µm. **`metal_routing`:** 15 µm wide.

| GDS layer | | Purpose |
|---|---|---|
| WG | 1/0 | both SiN stripes |
| HEATER | 10/0 | Pt heaters |
| METAL | 11/0 | wires and pads (contacts HEATER where they overlap) |
| PAD_OPEN | 12/0 | openings over pads |
| DEEP_TRENCH | 20/0 | air trenches beside heaters |
| FACET | 21/0 | chip edge |
| WG_NARROW | 105/0 | marker: tapers may go below 0.8 µm |
| TEXT, FLOORPLAN | 100/0, 104/0 | labels, outline (not fabricated) |

KLayout colours: `sin.lyp`. DRC: `python -m pdk.sin.drc`.

## Building blocks

| Cell | Result | How it was developed (`simulations/sin/`) |
|---|---|---|
| `straight` | n_g 1.655, dn_eff/dT 1.35e-5 /K | Tidy3D mode sweeps of width, thickness, gap, oxide (`wg_sweep`, `wg_model`) |
| `bend_euler`, `bend_s` | 0.0007 dB per 90° | bend-mode solves, checked with 3D FDTD (`bend_study`) |
| `directional_coupler` | 50:50 at 928 nm: gap 1.0 µm, 157.3 µm long | supermode design (`dc_supermodes`), set by 3D FDTD at two lengths (`dc_fdtd`); split spread ±4.9 % from fabrication, SiN thickness dominant (`dc_tolerance`) |
| `edge_coupler` | 0.69 dB per facet | tip width vs fiber-mode overlap (0.22 µm tip), taper length by EME (`edge_coupler`) |
| `phase_shifter` | 1 mm Pt heater, P_π ≈ 70 mW, 1.8 % crosstalk at 20 µm | 2D heat solves (Tidy3D and a local solver) + heated mode solves (`heater`) |
| `bond_pad` | 100 µm | – |

Layouts (`layouts/`): `mesh12_folded.py` (chip: 126 heaters, 252 pads, fold with equal path lengths), `test_die.py` (couplers and heaters), `tapeout.py` (both dies). All values: `constants.csv`.