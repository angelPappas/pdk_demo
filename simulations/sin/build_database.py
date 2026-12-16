"""
Task 9: INTERCONNECT compact models of the SiN waveguide parts, written into database/sin/.

From the simulation results (no new simulations):

    straight waveguide  wg_parameterized element: n_eff, n_g and D over 908-948 nm from
                        simulations/sin/wg_model/wg_model.json (task 6), at two temperatures
                        (dn_eff/dT from task 6), and the assumed loss (task 7).

    90 deg Euler bend   spar_fixed element (S-parameter file), footprint wg_radius (110 um):
                        |S21| from the integrated bend-mode radiation loss
                        (simulations/sin/bend_study/euler_estimate.csv, task 8) plus the
                        propagation loss over its path length; phase 2 pi n_eff L / lambda
                        with the straight guide's n_eff(lambda) (the bent-mode n_eff differs
                        by < 1e-4 at R >= 75 um). No reflection.

The S-bend and the 180 deg bend are modelled as straight guides of their path length
(their curvature stays >= 100 um for the defaults, where bend radiation is < 1e-5 dB).

Same JSON / S-parameter layout as the TFLN entries in database/passives/, so the
interconnect_interface scripts can build them.

Run from the repository root:
    uv run python -m simulations.sin.build_database
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pdk.sin.constants import CONSTANTS

ROOT = Path(__file__).resolve().parents[2]
WG_MODEL = ROOT / "simulations/sin/wg_model/wg_model.json"
EULER = ROOT / "simulations/sin/bend_study/euler_estimate.csv"
DB = ROOT / "database/sin/passives/waveguides"
C0 = 299792458.0
T0 = 300.0                    # K, temperature of the simulated n_eff
TEMPERATURES = [250.0, 450.0]  # K, grid of the parameterized waveguide (as for TFLN)
N_SPAR = 201                  # wavelength points in S-parameter files


def matrix(values, size) -> dict:
    return {"_complex": False, "_data": [float(v) for v in values], "_size": list(size), "_type": "matrix"}


def notes(items: dict) -> dict:
    return {"_data": [{"property": k, "value": v} for k, v in items.items()], "_type": "cell"}


def straight_waveguide(model: dict) -> dict:
    s = model["straight"]
    wl = np.array(model["wavelength_nm"]) * 1e-9
    neff = np.array(s["neff_fit"])
    ng = np.array(s["ng"])
    d_si = s["D_ps_nm_km"] * 1e-6                       # ps/(nm km) -> s/m^2
    dndt = model["thermal"]["dneff_dT_per_K"]
    loss_db_m = CONSTANTS["wg_loss_db_cm"] * 100
    n_t = np.concatenate([neff + dndt * (t - T0) for t in TEMPERATURES])
    size = (len(wl), len(TEMPERATURES), 1)
    return {
        "general": {
            "description": "SiN double-stripe waveguide (1.0 um wide, 2 x 65 nm, 250 nm gap), TE0, 908-948 nm",
            "prefix": "WG",
            "notes": notes({
                "wavelength_range": "908 - 948 nm (928 nm centred)",
                "source": "Tidy3D mode solver, TE0 (task 6); n_g and D from a quadratic fit of n_eff",
                "temperature": f"n_eff(T) = n_eff + {dndt:.4g} /K x (T - {T0:g} K), from the task 6 thermal sweep",
                "assumed": f"loss {CONSTANTS['wg_loss_db_cm']} dB/cm (task 7), not simulated",
            }),
        },
        "ports": {
            "opt_1": {"name": "opt_1", "dir": "Bidirectional", "loc": 0.5, "pos": "Left", "order": 1},
            "opt_2": {"name": "opt_2", "dir": "Bidirectional", "loc": 0.5, "pos": "Right", "order": 2},
        },
        "parameters": {
            "parameter_1": {"annotate": 0.0, "category": "Thermal", "default": "%temperature%", "kind": "Temperature",
                            "max": 10000.0, "min": 0.0, "name": "temperature", "unit": "K", "visible_to_user": 1.0},
            "length_parameter_1": {"annotate": 1.0, "category": "CML", "default": 1e-05, "kind": "Distance",
                                   "max": 1.0, "min": 0.0, "name": "wg_length", "unit": "um", "visible_to_user": 1.0},
        },
        "model_data": {
            "photonic_model": "wg_parameterized",
            "mode_data": {"_data": [{"ID": 1.0, "name": "TE"}], "_type": "cell"},
            "wavelength": matrix(wl, (len(wl), 1)),
            "parameter_1": matrix(TEMPERATURES, (len(TEMPERATURES), 1)),
            "neff": matrix(n_t, size),
            "ng": matrix(np.tile(ng, len(TEMPERATURES)), size),
            "loss": matrix(np.full(len(wl) * len(TEMPERATURES), loss_db_m), size),
            "D": matrix(np.full(len(wl) * len(TEMPERATURES), d_si), size),
            "number_of_taps_estimation": "disabled",
        },
        "QA": {
            "single_test": {"enable_single_test": 1.0, "parameters": {
                "wavelength": {"min": 9.18e-07, "max": 9.38e-07}, "length_parameter_1": 0.0002,
                "parameter_1": 300.0, "mode": 1}},
            "random_test": {"Nr": 20.0, "Nr_va": 3.0, "rand_seed": 123456, "parameters": {
                "wavelength_bands": {"_data": [{"name": "QD", "wavelength": {"min": 9.18e-07, "max": 9.38e-07}}],
                                     "_type": "cell"},
                "length_parameter_1": {"min": 5e-07, "max": 0.0005},
                "parameter_1": {"min": 250, "max": 450}}},
            "relative_tolerances": {"D": 0.005, "delay_time": 0.05, "loss": 0.001, "neff": 0.001, "ng": 0.002},
        },
    }


def sparams_two_port(freqs: np.ndarray, s21: np.ndarray, port2_pos: str) -> str:
    """Lumerical S-parameter text (as the TFLN entries): S11, S21, S12, S22 as |S| and phase."""
    lines = ['["opt_1","LEFT"]', f'["opt_2","{port2_pos}"]']
    zero = np.zeros_like(freqs)
    blocks = [("opt_1", "opt_1", zero), ("opt_1", "opt_2", s21), ("opt_2", "opt_1", s21), ("opt_2", "opt_2", zero)]
    order = np.argsort(freqs)
    for a, b, s in blocks:
        lines.append(f'("{a}","TE",1,"{b}",1,"transmission")')
        lines.append(f"({len(freqs)},3)")
        for i in order:
            lines.append(f"{freqs[i]:.15e} {abs(s[i]):.15e} {np.angle(s[i]):.15e}")
    return "\n".join(lines) + "\n"


def euler_bend(model: dict) -> tuple[dict, str]:
    radius = CONSTANTS["wg_radius"]
    eu = pd.read_csv(EULER)
    row = eu.loc[np.isclose(eu.footprint_um, radius)].iloc[0]
    length_m = row.length_um * 1e-6
    loss_db = row.euler_db_per_90 + CONSTANTS["wg_loss_db_cm"] * row.length_um * 1e-4
    # Dense wavelength grid from the quadratic n_eff fit: the phase must change by < pi
    # between neighbouring points, or the group delay cannot be recovered from the file.
    n0, n1, n2 = model["straight"]["neff_poly"]
    lam0 = model["config"]["lam0_nm"] * 1e-3                      # um
    wl_um = np.linspace(min(model["wavelength_nm"]), max(model["wavelength_nm"]), N_SPAR) * 1e-3
    x = wl_um - lam0
    neff = n0 + n1 * x + n2 * x**2
    wl = wl_um * 1e-6
    s21 = 10 ** (-loss_db / 20) * np.exp(1j * 2 * np.pi * neff * length_m / wl)
    name = "bend_euler_90_te_928_sin"
    meta = {
        "general": {
            "description": f"SiN double-stripe 90-degree Euler bend (p = 0.5), footprint R = {radius:g} um, TE0, 908-948 nm",
            "prefix": "WG",
            "notes": notes({
                "wavelength_range": "908 - 948 nm",
                "radius": f"{radius:g} um footprint, tightest radius {row.min_radius_um:.1f} um, path length {row.length_um:.1f} um",
                "loss": (f"{loss_db:.4f} dB: bend radiation {row.euler_db_per_90:.2g} dB (task 8, bend-mode loss "
                         f"integrated along the Euler curvature) + {CONSTANTS['wg_loss_db_cm']} dB/cm propagation; "
                         "a 3D FDTD check at R = 40 um (circular) showed the bend-mode estimate is conservative"),
                "phase": "2 pi n_eff L / lambda with the straight guide's n_eff; reflection not simulated",
            }),
        },
        "ports": {
            "opt_1": {"name": "opt_1", "dir": "Bidirectional", "loc": 0.5, "pos": "Left", "order": 1},
            "opt_2": {"name": "opt_2", "dir": "Bidirectional", "loc": 0.5, "pos": "Top", "order": 2},
        },
        "model_data": {
            "photonic_model": "spar_fixed",
            "mode_data": {"_data": [{"ID": 1.0, "name": "TE"}], "_type": "cell"},
            "number_of_taps_estimation": "group delay",
            "digital_filter_type": "FIR",
            "fir_taps": 1.0,
            "spar_filename": f"{name}_S_params.txt",
            "passivity_enforcement": "ignore",
            "reciprocity_enforcement": "ignore",
        },
        "QA": {
            "parameters": {"wavelength": {"min": 9.08e-07, "max": 9.48e-07}},
            "number_wavelength_points": 1000,
            "compare_time_abs_transmission": 0,
            "compare_time_bandwidth_fraction": 0.3,
            "reference_data_available": 1,
            "relative_tolerances": {"group_delay": 0.05},
            "absolute_tolerances": {"S_data": 0.0001, "S_regression": 1e-05, "S_time": 0.025, "power_dB": 1e-06,
                                    "passivity": 1e-05, "reciprocity": 1e-05, "wavelength_nm": 1e-05},
            "GD_qa_ports": {"_data": [matrix([1.0, 2.0], (1, 2)), matrix([2.0, 1.0], (1, 2))], "_type": "cell"},
        },
    }
    return meta, sparams_two_port(C0 / wl, s21, "RIGHT")


if __name__ == "__main__":
    model = json.loads(WG_MODEL.read_text())

    wg_name = "wg_te_928_sin"
    folder = DB / "wg_straight" / wg_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{wg_name}.json").write_text(json.dumps(straight_waveguide(model), indent=2))
    print("wrote", folder / f"{wg_name}.json")

    meta, spar = euler_bend(model)
    name = "bend_euler_90_te_928_sin"
    folder = DB / "wg_bend" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(meta, indent=2))
    (folder / f"{name}_S_params.txt").write_text(spar)
    print("wrote", folder / f"{name}.json", "+ S-parameters")
