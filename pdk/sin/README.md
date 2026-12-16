# SiN demo PDK (work in progress)

A silicon nitride PDK in GDSFactory for a 12-mode reconfigurable interferometer at 928 nm,
in the style of the chip in Quandela's Ascella platform (Maring et al., Nature Photonics 2024).
It mirrors the structure of the TFLN PDK in `pdk/tfln/`.

## Technology

Symmetric double-stripe SiN waveguide in SiO2 (TriPleX-like), TE polarisation, 928 nm.

| Layer | Material | Thickness | Status |
|---|---|---|---|
| Substrate | Si | - | |
| Bottom oxide | SiO2 | 8 µm | ≥ 3 µm for negligible leakage (task 5); final value from the heater study (task 17) |
| Lower stripe | Si3N4 | 65 nm | Chosen (task 5) |
| Between stripes | SiO2 | 250 nm | Chosen (task 5) |
| Upper stripe | Si3N4 | 65 nm | Chosen (task 5) |
| Top cladding | SiO2 | 8 µm | Placeholder = heater height (task 17) |
| Heater, routing metal | open | open | Task 17 |

Stripe width: 1.0 µm (chosen in task 5: single-mode TE, TE1 cutoff at ~1.13–1.15 µm). The stack
matches the QuiX 12-mode processor at 940 nm (de Goede et al., arXiv:2204.05768). All values live
in `constants.csv`.

Waveguide at 928 nm (task 5, `simulations/sin/wg_sweep/`): TE0 n_eff = 1.5117, n_g ≈ 1.653,
mode size (1/e² of |E|²) 1.20 × 0.91 µm. TM0 is also guided (n_eff = 1.4700), so the input
polarisation must be TE.

Compact model (task 6, `simulations/sin/wg_model/wg_model.json`): n_g = 1.6546,
dn_eff/dT = 1.347e-5 /K. Propagation loss: 0.2 dB/cm, an assumption (task 7): QuiX's 940 nm
processor implies at most ~0.24 dB/cm (3.4 dB insertion loss, 2 × 0.4 dB coupling, 10.7 cm path).

Bends (task 8): radiation per 90° falls ~4× per 10 µm of radius (0.065 dB at 50 µm, 0.0017 dB at
75 µm, < 1e-5 dB at 110 µm). A circular bend also loses at its two straight-to-bend junctions
(0.015 dB each at 110 µm). Euler bends avoid the junctions: ~0.0007 dB per 90° at a 110 µm
footprint.

## GDS layers

| Layer | GDS | Purpose |
|---|---|---|
| WG | 1/0 | Both SiN stripes (patterned together) |
| WG_TOP_REMOVE | 2/0 | Upper stripe removed (spot-size converter at the facet) |
| HEATER | 10/0 | Resistive heater on the top cladding |
| METAL | 11/0 | Routing to bond pads; contacts HEATER where they overlap |
| PAD_OPEN | 12/0 | Passivation opening over bond pads |
| DEEP_TRENCH | 20/0 | Optional thermal isolation trenches |
| FACET | 21/0 | Chip facet / dicing line |
| TEXT, PORT, PORT_ELECTRICAL, DEVREC, FLOORPLAN | 100–104 | Documentation, not fabricated |

## Cross-sections

- `wg`: double-stripe waveguide on WG. Bends are Euler bends (p = 0.5) with a 110 µm footprint;
  the smallest local radius allowed is 75 µm (task 8, `simulations/sin/bend_study/`).
- `metal_routing`: 10 µm METAL line with electrical ports.

## DRC

`python -m pdk.sin.drc` writes `sin.lydrc` (KLayout) and checks example shapes. Rule values are
assumed demo values in `constants.csv` (`drc_*`). Still to add: heater-to-waveguide alignment,
pad size and PAD_OPEN enclosure.

## Cells

None yet: added as they are designed (waveguides and bends, couplers, heaters, MZI, mesh).
