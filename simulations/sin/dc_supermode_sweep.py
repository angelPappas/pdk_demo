"""
Task 10, step 1: 50:50 directional coupler from the supermodes of two parallel guides.

For two double-stripe waveguides with an edge-to-edge gap g, the even and odd TE
supermodes have indices n_e > n_o. Light launched in one guide beats between them:

    power in the other guide   P(L) = sin^2(pi dn L / lambda),   dn = n_e - n_o
    full transfer              L_c  = lambda / (2 dn)
    50:50                      L_50 = lambda / (4 dn)

This covers the straight coupled section. The S-bends that bring the guides together and
apart also couple; that extra coupling is added from an exponential fit of dn(g) along the
S-bend gap profile (coupled-mode theory: the accumulated phase difference is the integral
of 2 pi dn(g(x)) / lambda dx). The 3D FDTD of the whole coupler (step 2) checks it.

Writes simulations/sin/dc_supermodes/dc_supermodes.csv and a figure.
Points already in the CSV are skipped, so an interrupted run continues.

Run from the repository root (local, no credits; ~30 s per gap):
    uv run --group sim python -m simulations.sin.dc_supermode_sweep
    uv run --group sim python -m simulations.sin.dc_supermode_sweep --plot-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simulations.sin import sin_common as sc

OUT = Path(__file__).with_name("dc_supermodes")
GAPS = np.round(np.arange(0.4, 2.001, 0.1), 2)   # um; multiples of the 20 nm lateral cell,
                                                 # so all stripe edges fall on grid lines
MARGIN = 5.0                                     # um of cladding beside each guide


def solve_gap(gap: float) -> dict:
    w = sc.WG_WIDTH
    ms = sc.mode_solver(sc.coupled_pair(gap), num_modes=2, span_y=2 * w + gap + 2 * MARGIN,
                        core_width=2 * w + gap, target_neff=sc.CONSTANTS["wg_neff"])
    d = ms.solve()
    y = np.asarray(d.Ey.y)
    out = {}
    for m in range(2):
        n = float(d.n_complex.isel(f=0, mode_index=m).values.real)
        ey = np.squeeze(d.Ey.isel(f=0, mode_index=m).values)
        iz = np.argmax(np.abs(ey).max(axis=0))
        right = ey[np.argmin(np.abs(y - (gap / 2 + w / 2))), iz]
        left = ey[np.argmin(np.abs(y + (gap / 2 + w / 2))), iz]
        parity = "even" if np.real(right * np.conj(left)) > 0 else "odd"
        if sc.te_fraction(d, m) < 0.5:
            raise RuntimeError(f"gap {gap}: mode {m} is not TE-like")
        out[parity] = n
    if set(out) != {"even", "odd"}:
        raise RuntimeError(f"gap {gap}: did not find one even and one odd TE supermode")
    dn = out["even"] - out["odd"]
    return dict(gap_um=gap, n_even=out["even"], n_odd=out["odd"], dn=dn,
                L_c_um=sc.WAVELENGTH / (2 * dn), L_50_um=sc.WAVELENGTH / (4 * dn))


def run() -> pd.DataFrame:
    csv = OUT / "dc_supermodes.csv"
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    for g in GAPS:
        if not df.empty and np.isclose(df.gap_um, g).any():
            continue
        print(f"gap {g:.2f} um ...", flush=True)
        df = pd.concat([df, pd.DataFrame([solve_gap(float(g))])], ignore_index=True).sort_values("gap_um")
        df.to_csv(csv, index=False)   # checkpoint
    return df


def dn_fit(df: pd.DataFrame) -> tuple[float, float]:
    """dn(g) = A exp(-g / g0): returns (A, g0)."""
    p = np.polyfit(df.gap_um, np.log(df.dn), 1)
    return float(np.exp(p[1])), float(-1 / p[0])


def s_bend_equivalent_length(gap: float, separation: float, s_len: float, a: float, g0: float) -> float:
    """Straight-coupler length that one S-bend (both arms moving apart) is equivalent to.

    The arms follow the bend_s profile from the coupler gap to the port separation
    (centre to centre), so gap(x) = gap + 2 dy (t - sin(2 pi t) / (2 pi)), t = x / s_len.
    """
    dy = (separation - (sc.WG_WIDTH + gap)) / 2
    t = np.linspace(0, 1, 20001)
    g = gap + 2 * dy * (t - np.sin(2 * np.pi * t) / (2 * np.pi))
    return float(np.trapezoid(np.exp(-(g - gap) / g0), s_len * t))


def design(df: pd.DataFrame, gap: float, separation: float, s_len: float) -> dict:
    """Straight length for 50:50 once both S-bends' coupling is counted."""
    # dn at the design gap from the solved points (log-interpolated), and the local decay
    # length of dn(g) around it for the S-bends (the global fit is off by ~1.5 % here)
    lg = np.log(df.dn.to_numpy())
    gaps = df.gap_um.to_numpy()
    dn = float(np.exp(np.interp(gap, gaps, lg)))
    g0 = float(-0.2 / (np.interp(gap + 0.1, gaps, lg) - np.interp(gap - 0.1, gaps, lg)))
    l50 = sc.WAVELENGTH / (4 * dn)
    l_eq = s_bend_equivalent_length(gap, separation, s_len, dn, g0)
    dy = (separation - (sc.WG_WIDTH + gap)) / 2
    return dict(gap_um=gap, port_separation_um=separation, s_bend_length_um=s_len,
                s_bend_min_radius_um=s_len**2 / (2 * np.pi * dy), L_50_no_bends_um=l50,
                s_bend_equivalent_um=l_eq, straight_length_um=l50 - 2 * l_eq,
                split_change_per_20nm_gap=float(np.pi / 4 * 0.02 / g0))


def plot(df: pd.DataFrame) -> None:
    a, g0 = dn_fit(df)
    g = np.linspace(df.gap_um.min(), df.gap_um.max(), 200)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].semilogy(df.gap_um, df.dn, "o", label="mode solver")
    ax[0].semilogy(g, a * np.exp(-g / g0), "-", label=f"fit: {a:.3g} exp(-g / {g0:.3f} µm)")
    ax[0].set(xlabel="Edge-to-edge gap (µm)", ylabel="n$_{even}$ − n$_{odd}$", title="Supermode splitting at 928 nm")
    ax[0].legend(fontsize=8)
    ax[1].semilogy(df.gap_um, df.L_50_um, "o-")
    ax[1].set(xlabel="Edge-to-edge gap (µm)", ylabel="L$_{50}$ (µm)", title="Straight length for 50:50 (no bends)")
    ax[1].grid(True, which="both", lw=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "dc_supermodes.png", dpi=150)
    plt.close(fig)
    print(f"fit: dn(g) = {a:.4g} exp(-g / {g0:.4f} um)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(OUT / "dc_supermodes.csv") if args.plot_only else run()
    print(df.round(6).to_string(index=False))
    plot(df)

    # Design for the PDK coupler (constants.csv: dc_gap, dc_port_separation, dc_s_bend_length)
    from pdk.sin.constants import CONSTANTS as C

    d = pd.DataFrame([design(df, g, C["dc_port_separation"], C["dc_s_bend_length"]) for g in (0.8, 1.0, 1.2)])
    d.to_csv(OUT / "dc_design.csv", index=False)
    print(d.round(3).to_string(index=False))
