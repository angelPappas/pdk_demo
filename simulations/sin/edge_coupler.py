"""
Task 14: edge coupler (spot-size converter) between the double-stripe waveguide and a fiber.

As in the reference chip (de Goede et al. 2022: horizontal taper, 0.4 dB expected coupling
loss, PM fiber input), both stripes are tapered laterally towards the facet. A narrow tip
pushes the mode out into the oxide until it matches the fiber mode.

Step 1, `modes` (local, no credits): TE0 of the double stripe vs tip width -> mode size,
n_eff, substrate leakage, and overlap with the fiber mode (Gaussian, MFD from constants;
an index-matched facet is assumed, so no Fresnel loss). Also overlap vs fiber MFD for the
chosen tip, since the MFD is an estimate.

Step 2, `eme` (cloud): the linear taper from the tip to the 1.0 um waveguide with EME and a
length sweep -> taper (adiabaticity) loss vs length. A straight taper has no lateral offset,
so EME's cells describe it exactly. Total coupling = fiber overlap x taper transmission.

Run from the repository root:
    uv run --group sim python -m simulations.sin.edge_coupler modes
    uv run --group sim python -m simulations.sin.edge_coupler modes --plot-only
    uv run --group sim python -m simulations.sin.edge_coupler eme --estimate
    uv run --group sim python -m simulations.sin.edge_coupler eme
    uv run --group sim python -m simulations.sin.edge_coupler eme --from-file
    uv run --group sim python -m simulations.sin.edge_coupler eme --diagnose    # port modes, S21 (free)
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

OUT = Path(__file__).with_name("edge_coupler")
C = sc.CONSTANTS
td = sc.td

# um; edges stay on the 20 nm lateral grid. Fine steps where the mode expands (near cutoff).
TIP_WIDTHS = np.round(np.concatenate([np.arange(0.16, 0.281, 0.02), np.arange(0.36, 1.001, 0.08)]), 2)
SPAN_Y, SPAN_Z, CENTER_Z = 18.0, 16.0, -2.0               # window reaches the Si substrate (box 8 um)
MFDS = np.round(np.arange(4.4, 7.01, 0.2), 2)             # um, for the MFD sensitivity


def fiber_mfd() -> float:
    return float(C.get("fiber_mfd", 5.6))


# ----------------------------------------------------------------------------------
# Step 1: tip modes and fiber overlap
# ----------------------------------------------------------------------------------
def solve_tip(width: float):
    # 4 modes around 1.49: the guided TE0 is the highest-index TE-like one (a search nearer
    # the cladding index returns cladding modes instead for wide guides)
    ms = sc.mode_solver(sc.waveguide(width), num_modes=4, span_y=SPAN_Y, span_z=SPAN_Z, center_z=CENTER_Z,
                        core_width=width, target_neff=1.49, min_steps_per_wvl=8)
    return ms.solve()


def field_grid(d, m: int = 0):
    ey = np.squeeze(np.asarray(d.Ey.isel(mode_index=m, f=0).values))
    y, z = np.asarray(d.Ey.y), np.asarray(d.Ey.z)
    return ey, y, z, np.gradient(y)[:, None] * np.gradient(z)[None, :]


def fiber_overlap(ey, y, z, da, mfd: float, z0: float = 0.0) -> float:
    """Power coupling to a Gaussian fiber mode (scalar overlap, TE field Ey)."""
    w0 = mfd / 2
    ef = np.exp(-((y[:, None]) ** 2 + (z[None, :] - z0) ** 2) / w0**2)
    num = np.abs(np.sum(ey * ef * da)) ** 2
    return float(num / (np.sum(np.abs(ey) ** 2 * da) * np.sum(ef**2 * da)))


def mode_size(ey, y, z, da) -> tuple[float, float]:
    """1/e^2 intensity diameters (2 x 2-sigma of |Ey|^2) laterally and vertically."""
    i = np.abs(ey) ** 2
    p = np.sum(i * da)
    yc = np.sum(i * da * y[:, None]) / p
    zc = np.sum(i * da * z[None, :]) / p
    sy = np.sqrt(np.sum(i * da * (y[:, None] - yc) ** 2) / p)
    sz = np.sqrt(np.sum(i * da * (z[None, :] - zc) ** 2) / p)
    return 4 * sy, 4 * sz


def run_modes() -> pd.DataFrame:
    csv = OUT / "tip_modes.csv"
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    mfd = fiber_mfd()
    for w in TIP_WIDTHS:
        if not df.empty and np.isclose(df.tip_width_um, w).any():
            continue
        print(f"tip width {w:.2f} um ...", flush=True)
        d = solve_tip(float(w))
        m = sc.te0_index(d, 0)                 # TE0 (the other mode may be TM0)
        ey, y, z, da = field_grid(d, m)
        dy, dz = mode_size(ey, y, z, da)
        n = complex(d.n_complex.isel(mode_index=m, f=0).values)
        row = dict(tip_width_um=w, n_eff=n.real, leakage_db_per_cm=sc.loss_db_per_cm(n),
                   te_fraction=sc.te_fraction(d, m), mode_dy_um=dy, mode_dz_um=dz,
                   overlap=fiber_overlap(ey, y, z, da, mfd))
        row["coupling_loss_db"] = -10 * np.log10(row["overlap"])
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).sort_values("tip_width_um")
        df.to_csv(csv, index=False)            # checkpoint
        np.savez_compressed(OUT / f"tip_field_w{w:.2f}.npz", ey=ey, y=y, z=z)
    return df


def best_tip(df: pd.DataFrame) -> float:
    return float(df.tip_width_um[df.overlap.idxmax()])


def mfd_sensitivity(w: float) -> pd.DataFrame:
    f = np.load(OUT / f"tip_field_w{w:.2f}.npz")
    ey, y, z = f["ey"], f["y"], f["z"]
    da = np.gradient(y)[:, None] * np.gradient(z)[None, :]
    rows = []
    for m in MFDS:
        o = fiber_overlap(ey, y, z, da, float(m))
        rows.append(dict(mfd_um=m, overlap=o, coupling_loss_db=-10 * np.log10(o)))
    # vertical misalignment at the nominal MFD
    for dz in (0.5, 1.0):
        o = fiber_overlap(ey, y, z, da, fiber_mfd(), z0=dz)
        print(f"tip {w:.2f} um: fiber {dz:.1f} um off-centre vertically -> {-10 * np.log10(o):.2f} dB")
    return pd.DataFrame(rows)


def plot_modes(df: pd.DataFrame) -> None:
    w = best_tip(df)
    ms = mfd_sensitivity(w)
    ms.to_csv(OUT / "mfd_sensitivity.csv", index=False)
    f = np.load(OUT / f"tip_field_w{w:.2f}.npz")
    fig, ax = plt.subplots(1, 4, figsize=(19, 4))
    ax[0].plot(df.tip_width_um, df.coupling_loss_db, "o-")
    ax[0].set(xlabel="Tip width (µm)", ylabel="Fiber coupling loss (dB)",
              title=f"Overlap with fiber mode (MFD {fiber_mfd():g} µm)")
    ax[0].axvline(w, color="k", ls=":", lw=0.8)
    ax[1].plot(df.tip_width_um, df.mode_dy_um, "o-", label="lateral")
    ax[1].plot(df.tip_width_um, df.mode_dz_um, "s-", label="vertical")
    ax[1].axhline(fiber_mfd(), color="gray", ls=":", lw=1, label="fiber MFD")
    ax[1].set(xlabel="Tip width (µm)", ylabel="1/e² diameter (µm)", title="Waveguide mode size")
    ax[1].legend(fontsize=8)
    ax[2].plot(ms.mfd_um, ms.coupling_loss_db, "o-")
    ax[2].set(xlabel="Fiber MFD (µm)", ylabel="Coupling loss (dB)", title=f"Tip {w:.2f} µm vs fiber MFD")
    i = np.abs(f["ey"])                       # field amplitude: shows the mode's extent better than |Ey|^2
    ax[3].pcolormesh(f["y"], f["z"], (i / i.max()).T, shading="auto", cmap="magma")
    ax[3].set(xlim=(-6, 6), ylim=(-6, 6), aspect="equal", xlabel="y (µm)", ylabel="z (µm)",
              title=f"|E$_y$| at the {w:.2f} µm tip")
    fig.tight_layout()
    fig.savefig(OUT / "tip_modes.png", dpi=150)
    plt.close(fig)
    print(df.round(4).to_string(index=False))
    print(ms.round(3).to_string(index=False))
    print(f"best tip: {w:.2f} um, {df.coupling_loss_db.min():.2f} dB")


# ----------------------------------------------------------------------------------
# Step 2: taper EME (cloud)
# ----------------------------------------------------------------------------------
LEAD = 2.0
W_SPLIT = 0.32                 # um: the taper's cells are fine from the tip up to this width
N_TIP_CELLS, N_REST_CELLS = 80, 30
NOMINAL_TAPER = 300.0          # um; the sweep scales it
TAPER_SCALES = [0.1, 0.2, 0.33, 0.5, 0.67, 1.0, 1.33, 1.67, 2.0, 3.0]


def taper_sim(tip: float):
    """Linear taper from the tip (at x = 0, the facet) to the waveguide width (x = NOMINAL_TAPER).

    The mode changes size fastest near the tip, so the first part of the taper (tip ->
    W_SPLIT) gets N_TIP_CELLS cells (~1 nm of width per cell) and the rest N_REST_CELLS.
    Stepping between cells costs a little light even for an infinitely long taper; that
    floor shows up as loss that stops falling with length, so check the long-length end.

    No Si substrate: in the EME's mode planes it produces a dense set of lossy substrate
    modes near the target index that crowd out the guided mode (first run, 2026-12-17).
    Its real effect, leakage at the tip, is ~4 dB/cm over a few tens of um (step 1), i.e.
    < 0.02 dB. Mode planes have PML; mirror symmetry in y (TE0: odd, PEC) and z (even, PMC).
    """
    w = C["wg_width"]
    x0, x1 = 0.0, NOMINAL_TAPER
    xs = x0 + (W_SPLIT - tip) / (w - tip) * (x1 - x0)
    verts = np.array([(x0 - LEAD - 5, -tip / 2), (x0, -tip / 2), (x1, -w / 2), (x1 + LEAD + 5, -w / 2),
                      (x1 + LEAD + 5, w / 2), (x1, w / 2), (x0, tip / 2), (x0 - LEAD - 5, tip / 2)])
    structs = [td.Structure(geometry=td.PolySlab(vertices=verts, slab_bounds=(z0, z1), axis=2), medium=sc.SIN)
               for z0, z1 in sc.stripe_z()]
    mode_spec = td.EMEModeSpec(num_modes=4, target_neff=1.50, num_pml=(12, 12))
    grid = td.EMECompositeGrid(
        subgrids=[td.EMEUniformGrid(num_cells=1, mode_spec=mode_spec),
                  td.EMEUniformGrid(num_cells=N_TIP_CELLS, mode_spec=mode_spec),
                  td.EMEUniformGrid(num_cells=N_REST_CELLS, mode_spec=mode_spec),
                  td.EMEUniformGrid(num_cells=1, mode_spec=mode_spec)],
        subgrid_boundaries=[x0, xs, x1],
    )
    n = N_TIP_CELLS + N_REST_CELLS + 2
    factors = np.ones((len(TAPER_SCALES), n))
    factors[:, 1:-1] = np.array(TAPER_SCALES)[:, None]
    zlo, zhi = sc.stripe_z()[0][0], sc.stripe_z()[1][1]
    return td.EMESimulation(
        center=((x0 - LEAD + x1 + LEAD) / 2, 0, 0), size=(x1 - x0 + 2 * LEAD, SPAN_Y, 14.0),
        medium=sc.SIO2, structures=structs, axis=0, symmetry=(0, -1, 1),
        freqs=[sc.freq(0.918), sc.freq(), sc.freq(0.938)],
        eme_grid_spec=grid, sweep_spec=td.EMELengthSweep(scale_factors=factors.tolist()),
        store_port_modes=True,
        grid_spec=td.GridSpec.auto(
            min_steps_per_wvl=10, wavelength=0.918,
            override_structures=[td.MeshOverrideStructure(
                geometry=td.Box.from_bounds((-td.inf, -1.5, zlo), (td.inf, 1.5, zhi)), dl=(None, 0.02, 0.01))],
        ),
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
    )


def core_fraction(modes, m: int, f: int, radius: float = 4.0) -> float:
    """Fraction of |E|^2 within `radius` um of the waveguide (y = 0, z = 0)."""
    e2 = 0.0
    for c in ("Ey", "Ez"):
        a = np.squeeze(np.asarray(getattr(modes, c).isel(mode_index=m, f=f).values))
        e2 = e2 + np.abs(a) ** 2
    y, z = np.asarray(modes.Ey.y), np.asarray(modes.Ey.z)
    da = np.gradient(y)[:, None] * np.gradient(z)[None, :]
    inside = (y[:, None] ** 2 + z[None, :] ** 2) < radius**2
    return float(np.sum(e2 * da * inside) / np.sum(e2 * da))


def te0_of(modes, f: int) -> int:
    """The waveguide's TE0: TE-like, and the most concentrated on the waveguide. (The Si
    substrate is inside the window and guides modes of much higher index, n ~ 3.5, which
    absorb strongly at 928 nm; picking the highest-index TE mode would select those.)"""
    tef = np.asarray(modes.pol_fraction.te.isel(f=f).values)
    n = len(tef)
    cand = [m for m in range(n) if tef[m] > 0.5] or list(range(n))
    return max(cand, key=lambda m: core_fraction(modes, m, f))


def diagnose_eme(data) -> None:
    """Port modes and the TE0 -> all-modes transmission at the nominal length (free)."""
    p1, p2 = data.port_modes_tuple
    si = TAPER_SCALES.index(1.0)
    for fi, wl in enumerate((0.918, 0.928, 0.938)):
        print(f"--- {wl * 1e3:.0f} nm")
        for name, pm in (("port 1 (tip)", p1), ("port 2 (1.0 um)", p2)):
            nc = np.asarray(pm.n_complex.isel(f=fi).values).ravel()
            tef = np.asarray(pm.pol_fraction.te.isel(f=fi).values).ravel()
            cf = [core_fraction(pm, m, fi) for m in range(len(nc))]
            print(f"{name}: n_eff {np.round(nc, 5)}")
            print(f"{' ' * len(name)}  TE fraction {np.round(tef, 3)}  core fraction {np.round(cf, 3)}"
                  f"  -> TE0 = mode {te0_of(pm, fi)}")
        s = np.asarray(data.smatrix.S21.isel(f=fi, sweep_index=si).transpose("mode_index_out", "mode_index_in").values)
        print("|S21|^2 (rows out, columns in):")
        print(np.round(np.abs(s) ** 2, 4))


def analyse_eme(data, tip: float) -> pd.DataFrame:
    p1, p2 = data.port_modes_tuple
    rows = []
    for fi, wl in enumerate((0.918, 0.928, 0.938)):
        i, o = te0_of(p1, fi), te0_of(p2, fi)
        for si, s in enumerate(TAPER_SCALES):
            t = abs(complex(data.smatrix.S21.isel(f=fi, sweep_index=si, mode_index_out=o, mode_index_in=i).values)) ** 2
            rows.append(dict(wavelength_nm=wl * 1e3, taper_length_um=s * NOMINAL_TAPER, transmission=t,
                             taper_loss_db=-10 * np.log10(t)))
    df = pd.DataFrame(rows)
    tm = pd.read_csv(OUT / "tip_modes.csv")
    fiber_db = float(tm.coupling_loss_db[np.isclose(tm.tip_width_um, tip)].iloc[0])
    df["total_loss_db"] = df.taper_loss_db + fiber_db       # fiber overlap at 928 nm + taper
    df.to_csv(OUT / "taper_eme.csv", index=False)
    print(f"fiber overlap loss at the {tip:.2f} um tip: {fiber_db:.3f} dB (928 nm)")
    fig, ax = plt.subplots(figsize=(6, 4))
    for wl, g in df.groupby("wavelength_nm"):
        ax.semilogy(g.taper_length_um, g.taper_loss_db.clip(lower=1e-4), "o-", label=f"{wl:.0f} nm")
    ax.set(xlabel="Taper length (µm)", ylabel="Taper loss (dB)", title=f"Linear taper {tip:.2f} → {C['wg_width']:g} µm (EME)")
    ax.legend()
    ax.grid(True, which="both", lw=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "taper_eme.png", dpi=150)
    plt.close(fig)
    print(df.round(4).to_string(index=False))
    return df


def run_eme(tip: float, estimate: bool, from_file: bool) -> None:
    path = OUT / "taper_eme.hdf5"
    if from_file:
        analyse_eme(td.EMESimulationData.from_file(str(path)), tip)
        return
    from tidy3d import web

    sim = taper_sim(tip)
    job = web.Job(simulation=sim, task_name=f"sin_edge_taper_tip{tip:.2f}", folder_name="pdk_demo_sin_edge", verbose=True)
    print(f"estimated maximum cost: {web.estimate_cost(job.task_id):.3f} FlexCredits")
    if estimate:
        web.delete(job.task_id)
        return
    data = job.run(path=str(path))
    print(f"billed cost: {web.real_cost(job.task_id):.3f} FlexCredits")
    analyse_eme(data, tip)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["modes", "eme"])
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--from-file", action="store_true")
    ap.add_argument("--diagnose", action="store_true", help="eme: print port modes and S21 from the saved file")
    ap.add_argument("--tip", type=float, default=C.get("ec_tip_width", None), help="tip width for the EME (um)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.step == "modes":
        df = pd.read_csv(OUT / "tip_modes.csv") if args.plot_only else run_modes()
        plot_modes(df)
    else:
        if args.diagnose:
            diagnose_eme(td.EMESimulationData.from_file(str(OUT / "taper_eme.hdf5")))
        else:
            run_eme(float(args.tip), args.estimate, args.from_file)
