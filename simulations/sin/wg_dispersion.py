"""
Task 6: compact model of the chosen SiN waveguide (TE0, 928 nm): dispersion and temperature.

1. Dispersion: TE0 n_eff from 908 to 948 nm (11 wavelengths, one mode solve), fitted with
   a quadratic around 928 nm:

       n_eff(lambda) = n0 + n1 x + n2 x^2,      x = lambda - 928 nm   (in um)
       n_g           = n_eff - lambda * dn_eff/dlambda
       D             = -(lambda / c) * d^2 n_eff / dlambda^2           (ps / (nm km))

   n_g sets the delay of every path (path-length matching against the ~92 ps photon) and
   the free spectral range of unbalanced MZIs on the test die.

2. Temperature: TE0 n_eff at 928 nm for a uniform temperature rise dT = 0, 10, 20, 30 K,
   with n(T) = n(T0) + dn/dT * dT for SiN and SiO2 (thermal expansion neglected). The
   slope dn_eff/dT is what a heater acts on: the phase shift of a heated section of
   length L is  dphi = 2 pi / lambda * dn_eff/dT * <dT> * L, with <dT> the temperature
   rise seen by the mode (from the heater simulation, task 17).

Writes simulations/sin/wg_model/wg_model.json (same layout as the TFLN wg_model.json,
plus a "thermal" block; "bend" is filled by the bend study, task 8) and a figure.

Run from the repository root:
    uv run --group sim python -m simulations.sin.wg_dispersion            # local, ~5-10 min
    uv run --group sim python -m simulations.sin.wg_dispersion --remote   # Tidy3D cloud
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulations.sin import sin_common as sc

OUT = Path(__file__).with_name("wg_model")
WAVELENGTHS = np.round(np.arange(0.908, 0.9481, 0.004), 4)     # um
DELTA_T = [0.0, 10.0, 20.0, 30.0]                               # K


def dispersion(remote: bool) -> dict:
    ms = sc.mode_solver(sc.waveguide(), wavelength=WAVELENGTHS, num_modes=2)
    data = sc.solve(ms, remote, "sin_wg_dispersion", str(OUT / "dispersion.hdf5"))
    wls = sc.td.C_0 / np.asarray(data.n_complex.f)              # um, in the solver's order
    order = np.argsort(wls)
    neff, te, loss = [], [], []
    for i in order:
        m = sc.te0_index(data, i)
        n_c = complex(data.n_complex.isel(f=i, mode_index=m).values)
        neff.append(n_c.real)
        te.append(sc.te_fraction(data, m, i))
        loss.append(sc.loss_db_per_cm(n_c, wls[i]))
    wls = wls[order]
    neff = np.array(neff)

    x = wls - sc.WAVELENGTH
    n2, n1, n0 = np.polyfit(x, neff, 2)
    fit = n0 + n1 * x + n2 * x**2
    ng = fit - wls * (n1 + 2 * n2 * x)
    d_ps = -(sc.WAVELENGTH * 1e-6 / 299792458.0) * (2 * n2 * 1e12) * 1e6   # ps/(nm km)
    return dict(
        neff=list(neff),
        te_fraction=te,
        loss_dB_cm=loss,
        neff_poly=[n0, n1, n2],
        neff_fit=list(fit),
        ng=list(ng),
        D_ps_nm_km=float(d_ps),
        ng_928=float(n0 - sc.WAVELENGTH * n1),
        fit_residual_max=float(np.max(np.abs(neff - fit))),
    ), list(wls * 1e3)


def thermal(remote: bool) -> dict:
    neff = []
    grid = sc.frozen_grid(sc.mode_solver(sc.waveguide(), num_modes=2))   # same grid at every dT
    for dt in DELTA_T:
        sin = sc.heated(sc.SIN, sc.DNDT_SIN, dt)
        sio2 = sc.heated(sc.SIO2, sc.DNDT_SIO2, dt)
        ms = sc.mode_solver(sc.waveguide(medium=sin), num_modes=2, clad_medium=sio2,
                            target_neff=sc.index(sc.SIN) + sc.DNDT_SIN * dt, grid_spec=grid)
        data = sc.solve(ms, remote, f"sin_wg_thermal_dT{dt:g}", str(OUT / f"thermal_dT{dt:g}.hdf5"))
        m = sc.te0_index(data, 0)
        neff.append(float(data.n_complex.isel(f=0, mode_index=m).values.real))
        print(f"  dT = {dt:4.0f} K: n_eff = {neff[-1]:.6f}")
    slope = float(np.polyfit(DELTA_T, neff, 1)[0])
    # Fraction of the response that comes from each material (linear in the two dn/dT):
    # dneff/dT = G_SiN * dn_SiN/dT + G_SiO2 * dn_SiO2/dT, with G_SiN + G_SiO2 ~ n_g/n_eff
    return dict(
        delta_T_K=DELTA_T,
        neff=neff,
        dneff_dT_per_K=slope,
        dn_dT_SiN=sc.DNDT_SIN,
        dn_dT_SiO2=sc.DNDT_SIO2,
        L_pi_um_per_K=float(sc.WAVELENGTH / (2 * slope)),   # heated length x dT for a pi shift
    )


def plot(model: dict) -> None:
    s, t = model["straight"], model["thermal"]
    wl = np.array(model["wavelength_nm"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(wl, s["neff"], "o", label="mode solver")
    ax[0].plot(wl, s["neff_fit"], "-", label="quadratic fit")
    ax[0].set(xlabel="Wavelength (nm)", ylabel="n$_{eff}$ (TE0)", title="Effective index")
    ax[1].plot(wl, s["ng"], "-")
    ax[1].set(xlabel="Wavelength (nm)", ylabel="n$_g$ (TE0)",
              title=f"Group index: {s['ng_928']:.4f} at 928 nm, D = {s['D_ps_nm_km']:.0f} ps/(nm km)")
    ax[2].plot(t["delta_T_K"], t["neff"], "o-")
    ax[2].set(xlabel="Uniform temperature rise ΔT (K)", ylabel="n$_{eff}$ (TE0) at 928 nm",
              title=f"dn$_{{eff}}$/dT = {t['dneff_dT_per_K']:.3e} /K")
    for a in ax:
        a.axvline(928, color="k", lw=0.5, ls=":") if a is not ax[2] else None
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "wg_model.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--remote", action="store_true", help="run on the Tidy3D cloud (uses FlexCredits)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    print("dispersion ...")
    straight, wl_nm = dispersion(args.remote)
    print(f"  n_eff = {straight['neff_poly'][0]:.5f}, n_g = {straight['ng_928']:.4f}, "
          f"D = {straight['D_ps_nm_km']:.0f} ps/(nm km)")
    print("temperature ...")
    therm = thermal(args.remote)
    print(f"  dn_eff/dT = {therm['dneff_dT_per_K']:.3e} /K  ->  pi shift needs "
          f"heated length x dT = {therm['L_pi_um_per_K']:.0f} um K")

    model = dict(
        config=dict(width_um=sc.WG_WIDTH, sin_thickness_um=sc.SIN_T, sin_gap_um=sc.SIN_GAP,
                    box_um=sc.BOX_T, lam0_nm=sc.WAVELENGTH * 1e3, polarization="TE0",
                    solver="tidy3d cloud (subpixel)" if args.remote else "tidy3d local"),
        wavelength_nm=wl_nm,
        straight=straight,
        thermal=therm,
        bend={},
    )
    with open(OUT / "wg_model.json", "w") as f:
        json.dump(model, f, indent=1)
    plot(model)
    print("results in", OUT)
