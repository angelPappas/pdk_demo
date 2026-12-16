"""
Task 5: double-stripe SiN waveguide at 928 nm (Tidy3D mode solver, local, no credits).

Four sweeps around the baseline stack (pdk/sin/constants.csv):

    width      stripe width            -> n_eff of every guided mode, single-mode range,
                                          group index, mode size
    thickness  thickness of each stripe -> n_eff, n_g and mode size of TE0 / TM0
    gap        oxide between stripes   -> same
    box        bottom-oxide thickness  -> substrate leakage (dB/cm), with the Si substrate
                                          inside the simulation window

By default each point is solved at 928 nm only. With --with-ng each point is solved at
three wavelengths (928 nm and +-5 nm) and the group index comes from a central
difference, n_g = n_eff - lambda * dn_eff/dlambda; that is ~3x slower, so it is meant for
the final geometry rather than the whole sweep.

Results are written to simulations/sin/wg_sweep/ (one CSV per sweep, plus figures).
Points already in a CSV are skipped, so an interrupted run continues where it stopped.

Run from the repository root:
    uv run --group sim python -m simulations.sin.wg_sweep                  # all sweeps
    uv run --group sim python -m simulations.sin.wg_sweep --sweeps width   # one sweep
    uv run --group sim python -m simulations.sin.wg_sweep --quick          # coarser steps
    uv run --group sim python -m simulations.sin.wg_sweep --plot-only      # redraw figures

On the Tidy3D cloud instead (needs your API key, uses FlexCredits; all points of a
sweep run in parallel, and the cloud solver uses subpixel averaging):
    uv run --group sim python -m simulations.sin.wg_sweep --remote --estimate   # cost only
    uv run --group sim python -m simulations.sin.wg_sweep --remote              # run

One solve takes ~1 min (~3 min with --with-ng) and ~3 GB of RAM.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simulations.sin import sin_common as sc

OUT = Path(__file__).with_name("wg_sweep")
DWL = 0.005                      # um, wavelength step for the group index
N_CLAD = sc.index(sc.SIO2)       # a mode is guided if n_eff > N_CLAD + GUIDE_MARGIN
GUIDE_MARGIN = 1e-3

SWEEPS = {
    # name: (parameter, full values, quick values)
    "width": ("width", np.round(np.arange(0.6, 2.01, 0.1), 3), np.round(np.arange(0.6, 2.01, 0.2), 3)),
    "thickness": ("sin_t", np.round(np.arange(0.045, 0.0951, 0.01), 3), np.round(np.arange(0.045, 0.0951, 0.02), 3)),
    "gap": ("sin_gap", np.round(np.arange(0.15, 0.401, 0.05), 3), np.round(np.arange(0.15, 0.401, 0.1), 3)),
    "box": ("box_t", np.round(np.arange(1.0, 3.01, 0.5), 2), np.round(np.arange(1.0, 3.01, 1.0), 2)),
}


# ----------------------------------------------------------------------------------
# Mode analysis
# ----------------------------------------------------------------------------------
def mode_size(data, mode_index: int, f_index: int) -> tuple[float, float, float]:
    """1/e^2 full width (y), full height (z) of |E|^2, and effective area (um^2)."""
    e2 = sum(
        np.abs(np.squeeze(getattr(data, c).isel(mode_index=mode_index, f=f_index).values)) ** 2
        for c in ("Ex", "Ey", "Ez")
    )
    y = np.asarray(data.Ey.y)
    z = np.asarray(data.Ey.z)
    iy, iz = np.unravel_index(np.argmax(e2), e2.shape)
    thr = e2.max() / np.e**2

    def extent(coord, line):
        """Distance between the two 1/e^2 crossings, linearly interpolated between grid points."""
        i = np.flatnonzero(line >= thr)
        if i.size == 0 or i[0] == 0 or i[-1] == len(line) - 1:
            return np.nan                       # mode reaches the window edge
        lo, hi = i[0], i[-1]
        y_lo = np.interp(thr, [line[lo - 1], line[lo]], [coord[lo - 1], coord[lo]])
        y_hi = np.interp(thr, [line[hi + 1], line[hi]], [coord[hi + 1], coord[hi]])
        return float(y_hi - y_lo)

    dy = np.gradient(y)[:, None]
    dz = np.gradient(z)[None, :]
    a_eff = float((e2 * dy * dz).sum() ** 2 / ((e2**2) * dy * dz).sum())
    return extent(y, e2[:, iz]), extent(z, e2[iy, :]), a_eff


def analyse(data) -> list[dict]:
    """One row per mode at the centre wavelength (group index only if 3 wavelengths)."""
    n = np.asarray(data.n_complex.values)             # shape (f, mode)
    wls = sc.td.C_0 / np.asarray(data.n_complex.f)    # um
    c = n.shape[0] // 2                               # centre wavelength index
    rows = []
    for m in range(n.shape[1]):
        n_c = complex(n[c, m])
        if n.shape[0] == 3:
            n_g = n_c.real - wls[1] * (n[2, m].real - n[0, m].real) / (wls[2] - wls[0])
        else:
            n_g = np.nan
        w, h, a = mode_size(data, m, c)
        rows.append(
            dict(
                mode=m,
                n_eff=n_c.real,
                n_g=n_g,
                te_fraction=sc.te_fraction(data, m, c),
                loss_db_cm=sc.loss_db_per_cm(n_c),
                guided=bool(n_c.real > N_CLAD + GUIDE_MARGIN),
                mode_width=w,
                mode_height=h,
                a_eff=a,
            )
        )
    return rows


def build(param: str, value: float, with_ng: bool = False):
    """Mode solver for one sweep point, and the stack values it uses."""
    geo = dict(width=sc.WG_WIDTH, sin_t=sc.SIN_T, sin_gap=sc.SIN_GAP, box_t=sc.BOX_T)
    geo[param] = float(value)
    wls = np.array([sc.WAVELENGTH - DWL, sc.WAVELENGTH, sc.WAVELENGTH + DWL]) if with_ng else np.array([sc.WAVELENGTH])
    kw = dict(
        wavelength=wls,
        core_width=geo["width"],
        sin_t=geo["sin_t"],
        sin_gap=geo["sin_gap"],
        box_t=geo["box_t"],
    )
    if param == "box_t":
        # Window from 1 um into the substrate up to 4 um above the core, so the
        # substrate and the PML below it are inside: leakage shows up in Im(n_eff).
        z_bot = sc.core_bottom(geo["sin_t"], geo["sin_gap"]) - geo["box_t"] - 1.0
        z_top = 4.0
        kw.update(num_modes=2, span_z=z_top - z_bot, center_z=(z_top + z_bot) / 2, with_substrate=True,
                  target_neff=1.52)   # near TE0/TM0, away from the lossy modes inside the Si
    else:
        # The width sweep asks for a 3rd mode to see where a higher-order mode becomes
        # guided. That 3rd mode is usually an unguided cladding mode, which the solver
        # converges on slowly (~4x the time), so the other sweeps ask only for TE0 and TM0.
        kw.update(num_modes=3 if param == "width" else 2)
    ms = sc.mode_solver(sc.waveguide(geo["width"], sin_t=geo["sin_t"], sin_gap=geo["sin_gap"]), **kw)
    return ms, geo


def solve_point(param: str, value: float, with_ng: bool = False) -> list[dict]:
    """Solve one point locally (no credits)."""
    ms, geo = build(param, value, with_ng)
    t0 = time.time()
    rows = analyse(ms.solve())
    for r in rows:
        r.update(geo, solve_s=round(time.time() - t0, 1))
    return rows


def run_remote(name: str, quick: bool, with_ng: bool, estimate_only: bool) -> None:
    """Run the missing points of a sweep on the Tidy3D cloud, all in parallel (uses FlexCredits).

    The cloud mode solver also uses subpixel averaging, which the local one lacks, so
    its n_eff does not depend on how the grid falls on the thin stripes.
    """
    from tidy3d import web

    param, full, coarse = SWEEPS[name]
    csv = OUT / f"{name}_sweep.csv"
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    todo = [v for v in (coarse if quick else full) if df.empty or not np.isclose(df[param], v).any()]
    if not todo:
        print(f"[{name}] nothing to run")
        return
    sims, geos = {}, {}
    for v in todo:
        ms, geo = build(param, v, with_ng)
        key = f"{name}_{param}_{v:g}"
        sims[key] = sc.td.ModeSimulation.from_simulation(
            ms.simulation, plane=ms.plane, mode_spec=ms.mode_spec, freqs=ms.freqs
        )
        geos[key] = geo
    batch = web.Batch(simulations=sims, folder_name="pdk_demo_sin_wg_sweep", verbose=True)
    cost = batch.estimate_cost()
    print(f"[{name}] {len(sims)} mode solves, estimated maximum cost: {cost:.3f} FlexCredits")
    if estimate_only:
        batch.delete()                      # remove the uploaded tasks, nothing was run
        return
    results = batch.run(path_dir=str(OUT / "remote_data"))
    for key, data in results.items():
        rows = analyse(data.modes)
        for r in rows:
            r.update(geos[key], solve_s=np.nan)
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    df.sort_values([param, "mode"]).to_csv(csv, index=False)
    print(f"[{name}] billed cost: {batch.real_cost():.3f} FlexCredits")


def run(name: str, quick: bool, with_ng: bool = False) -> pd.DataFrame:
    param, full, coarse = SWEEPS[name]
    csv = OUT / f"{name}_sweep.csv"
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    for v in coarse if quick else full:
        if not df.empty and np.isclose(df[param], v).any():
            continue
        print(f"[{name}] {param} = {v} ...", flush=True)
        df = pd.concat([df, pd.DataFrame(solve_point(param, v, with_ng))], ignore_index=True)
        df.sort_values([param, "mode"]).to_csv(csv, index=False)   # checkpoint
    return df.sort_values([param, "mode"])


# ----------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------
def fundamental(df: pd.DataFrame, param: str, te: bool) -> pd.DataFrame:
    """Highest-index guided TE (te=True) or TM mode at each sweep value."""
    sel = df[(df.te_fraction > 0.5) == te]
    return sel.loc[sel.groupby(param).n_eff.idxmax()].sort_values(param)


def plot_width(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for te, mk, lab in ((True, "o", "TE-like"), (False, "s", "TM-like")):
        sel = df[(df.te_fraction > 0.5) == te]
        g = sel[sel.guided]
        ax[0].scatter(g.width, g.n_eff, marker=mk, label=f"{lab} (guided)")
    ax[0].axhline(N_CLAD, color="gray", ls="--", lw=1, label="SiO$_2$ cladding")
    ax[0].set(xlabel="Stripe width (µm)", ylabel="n$_{eff}$", title="Guided modes at 928 nm")
    ax[0].legend(fontsize=8)
    for te, lab in ((True, "TE0"), (False, "TM0")):
        f = fundamental(df[df.guided], "width", te)
        if f.n_g.notna().any():
            ax[1].plot(f.width, f.n_g, "o-", label=lab)
        ax[2].plot(f.width, f.mode_width, "o-", label=f"{lab} width")
        ax[2].plot(f.width, f.mode_height, "s--", label=f"{lab} height")
    ax[1].set(xlabel="Stripe width (µm)", ylabel="n$_g$", title="Group index")
    if df.n_g.notna().any():
        ax[1].legend(fontsize=8)
    else:
        ax[1].text(0.5, 0.5, "not computed\n(run with --with-ng)", ha="center", va="center", transform=ax[1].transAxes)
    ax[2].set(xlabel="Stripe width (µm)", ylabel="1/e$^2$ size of |E|$^2$ (µm)", title="Mode size")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.axvline(sc.WG_WIDTH, color="k", lw=0.5, ls=":")
    fig.tight_layout()
    fig.savefig(OUT / "width_sweep.png", dpi=150)
    plt.close(fig)


def plot_stack(name: str, title: str, df: pd.DataFrame, param: str, xlabel: str, baseline: float) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for te, lab in ((True, "TE0"), (False, "TM0")):
        f = fundamental(df[df.guided], param, te)
        x = f[param] * 1e3
        ax[0].plot(x, f.n_eff, "o-", label=lab)
        if f.n_g.notna().any():
            ax[1].plot(x, f.n_g, "o-", label=lab)
        ax[2].plot(x, f.mode_width, "o-", label=f"{lab} width")
        ax[2].plot(x, f.mode_height, "s--", label=f"{lab} height")
    ax[0].axhline(N_CLAD, color="gray", ls="--", lw=1)
    ax[0].set(xlabel=xlabel, ylabel="n$_{eff}$")
    ax[1].set(xlabel=xlabel, ylabel="n$_g$")
    ax[2].set(xlabel=xlabel, ylabel="1/e$^2$ size of |E|$^2$ (µm)")
    for a in ax:
        a.axvline(baseline * 1e3, color="k", lw=0.5, ls=":")
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8)
    if df.n_g.isna().all():
        ax[1].text(0.5, 0.5, "not computed\n(run with --with-ng)", ha="center", va="center", transform=ax[1].transAxes)
    fig.suptitle(f"{title} sweep at 928 nm (width {sc.WG_WIDTH} µm)")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_sweep.png", dpi=150)
    plt.close(fig)


def plot_box(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for te, lab in ((True, "TE0"), (False, "TM0")):
        f = fundamental(df, "box_t", te)
        ok = f.loss_db_cm > 0
        ax.semilogy(f.box_t[ok], f.loss_db_cm[ok], "o-", label=lab)
        if ok.sum() >= 2:   # exponential fit -> oxide needed for 0.01 dB/cm
            p = np.polyfit(f.box_t[ok], np.log(f.loss_db_cm[ok]), 1)
            b_req = (np.log(0.01) - p[1]) / p[0]
            ax.axvline(b_req, ls=":", lw=1, color=ax.lines[-1].get_color())
            ax.text(b_req, 0.012, f" {lab}: {b_req:.1f} µm", fontsize=8)
            print(f"{lab}: leakage < 0.01 dB/cm needs bottom oxide >= {b_req:.2f} um")
    ax.axhline(0.01, color="gray", ls="--", lw=1)
    ax.set(xlabel="Bottom oxide thickness (µm)", ylabel="Substrate leakage (dB/cm)",
           title="Leakage into the Si substrate at 928 nm")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "box_leakage.png", dpi=150)
    plt.close(fig)


def plot_all() -> None:
    files = {n: OUT / f"{n}_sweep.csv" for n in SWEEPS}
    if files["width"].exists():
        plot_width(pd.read_csv(files["width"]))
    if files["thickness"].exists():
        plot_stack("thickness", "Stripe thickness", pd.read_csv(files["thickness"]), "sin_t", "Stripe thickness (nm)", sc.SIN_T)
    if files["gap"].exists():
        plot_stack("gap", "Stripe gap", pd.read_csv(files["gap"]), "sin_gap", "Oxide between stripes (nm)", sc.SIN_GAP)
    if files["box"].exists():
        plot_box(pd.read_csv(files["box"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweeps", nargs="+", default=list(SWEEPS), choices=list(SWEEPS))
    ap.add_argument("--quick", action="store_true", help="coarser steps (about half the points)")
    ap.add_argument("--with-ng", action="store_true", help="also compute the group index (3 wavelengths, ~3x slower)")
    ap.add_argument("--remote", action="store_true", help="run on the Tidy3D cloud, all points in parallel (uses FlexCredits)")
    ap.add_argument("--estimate", action="store_true", help="with --remote: only upload and print the estimated cost, run nothing")
    ap.add_argument("--plot-only", action="store_true", help="only redraw figures from the CSVs")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.plot_only:
        for name in args.sweeps:
            if args.remote:
                run_remote(name, args.quick, args.with_ng, args.estimate)
            else:
                run(name, args.quick, args.with_ng)
    if not args.estimate:
        plot_all()
    print("results in", OUT)
