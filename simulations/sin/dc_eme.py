"""
SUPERSEDED by dc_fdtd.py: with uniform EME cells the S-bends become a staircase of lateral
jumps and ~98 % of the light is lost numerically (see --diagnose). Kept for reference.

Task 11: the whole 50:50 directional coupler (S-bends included) with Tidy3D EME (cloud).

EME (eigenmode expansion) cuts the coupler into cells along x, solves the modes of each
cell's cross-section and joins them, which suits a long, slowly varying device far better
than 3D FDTD. One run also sweeps the straight coupled length (EMELengthSweep scales only
the straight cell), so the 50:50 length comes out directly, at three wavelengths.

Port basis: at the ports the arms are 20 um apart, so their two TE modes are degenerate and
the solver may return any mixture of "bottom arm" and "top arm". The S-matrix is therefore
converted to the local arm modes: each local mode is a port mode restricted to one half
(y < 0 or y > 0), and the conversion uses E x H* overlaps (as in the bend study).

Writes simulations/sin/dc_eme/dc_eme.csv (bar, cross, excess loss vs straight length and
wavelength) and a figure.

Run from the repository root (needs your Tidy3D API key, uses FlexCredits):
    uv run --group sim python -m simulations.sin.dc_eme --estimate     # cost only
    uv run --group sim python -m simulations.sin.dc_eme                # run
    uv run --group sim python -m simulations.sin.dc_eme --from-file    # re-analyse saved data
    uv run --group sim python -m simulations.sin.dc_eme --diagnose     # inspect saved data (free)
    uv run --group sim python -m simulations.sin.dc_eme --check-basis  # local test of the basis conversion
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

OUT = Path(__file__).with_name("dc_eme")
C = sc.CONSTANTS
LEAD = 2.0                      # um of straight lead before and after the coupler
MARGIN = 6.0                    # um of cladding beside the outer arms
N_BEND_CELLS = 30               # EME cells per S-bend
NUM_MODES = 4                   # modes per cell (TE even/odd + TM even/odd)
WAVELENGTHS = [0.918, 0.928, 0.938]
SCALES = np.round(np.linspace(0.6, 1.4, 17), 3)   # straight-section length / nominal


# ----------------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------------
def coupler_polygons() -> list[np.ndarray]:
    from pdk.sin import pdk  # noqa: F401  (activates the PDK)
    from pdk.sin.cells.directional_coupler import directional_coupler

    polys = directional_coupler().get_polygons_points(layers=("WG",))
    return [np.asarray(p, dtype=float) for p in (list(polys.values())[0] if isinstance(polys, dict) else polys)]


def eme_sim():
    td = sc.td
    s, length, sep, w = C["dc_s_bend_length"], C["dc_length"], C["dc_port_separation"], C["wg_width"]
    x_end = 2 * s + length
    structs = []
    for z0, z1 in sc.stripe_z():
        for p in coupler_polygons():
            structs.append(td.Structure(geometry=td.PolySlab(vertices=p, slab_bounds=(z0, z1), axis=2), medium=sc.SIN))
        for y0 in (-sep / 2, sep / 2):   # straight leads, overlapping the cell's ends
            structs.append(td.Structure(geometry=td.Box.from_bounds((-LEAD - 5, y0 - w / 2, z0), (0.01, y0 + w / 2, z1)), medium=sc.SIN))
            structs.append(td.Structure(geometry=td.Box.from_bounds((x_end - 0.01, y0 - w / 2, z0), (x_end + LEAD + 5, y0 + w / 2, z1)), medium=sc.SIN))
    size = (x_end + 2 * LEAD, sep + w + 2 * MARGIN, 6.0)
    center = (x_end / 2, 0, 0)

    mode_spec = td.EMEModeSpec(num_modes=NUM_MODES, target_neff=C["wg_neff"])
    grid = td.EMECompositeGrid(
        subgrids=[
            td.EMEUniformGrid(num_cells=N_BEND_CELLS, mode_spec=mode_spec),   # lead + S-bend in
            td.EMEUniformGrid(num_cells=1, mode_spec=mode_spec),              # straight coupled section
            td.EMEUniformGrid(num_cells=N_BEND_CELLS, mode_spec=mode_spec),   # S-bend out + lead
        ],
        subgrid_boundaries=[s, s + length],
    )
    n_cells = 2 * N_BEND_CELLS + 1
    factors = np.ones((len(SCALES), n_cells))
    factors[:, N_BEND_CELLS] = SCALES                  # scale only the straight cell
    zlo, zhi = sc.stripe_z()[0][0], sc.stripe_z()[1][1]
    return td.EMESimulation(
        center=center, size=size, medium=sc.SIO2, structures=structs,
        axis=0, freqs=[td.C_0 / wl for wl in WAVELENGTHS],
        eme_grid_spec=grid,
        sweep_spec=td.EMELengthSweep(scale_factors=factors.tolist()),
        store_port_modes=True,
        symmetry=(0, 0, 1),   # stack is mirror-symmetric in z; TE has even in-plane E
        grid_spec=td.GridSpec.auto(
            min_steps_per_wvl=12, wavelength=min(WAVELENGTHS),
            override_structures=[td.MeshOverrideStructure(
                geometry=td.Box.from_bounds((-td.inf, -td.inf, zlo), (td.inf, td.inf, zhi)), dl=(None, None, 0.02))],
        ),
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
    )


# ----------------------------------------------------------------------------------
# Local-arm basis
# ----------------------------------------------------------------------------------
def _fields(modes, m: int, f: int):
    comp = {}
    for c in ("Ey", "Ez", "Hy", "Hz"):
        a = getattr(modes, c).isel(mode_index=m, f=f)
        comp[c] = np.squeeze(np.asarray(a.values))
    y = np.asarray(modes.Ey.y)
    z = np.asarray(modes.Ey.z)
    return comp, y, z


def _cross(a, b, da):   # integral of (E_a x H_b*) . x
    return np.sum((a["Ey"] * np.conj(b["Hz"]) - a["Ez"] * np.conj(b["Hy"])) * da)


def local_amplitudes(modes, f: int) -> np.ndarray:
    """A[k, m]: amplitude of port mode m in the local mode of arm k (0: y < 0, 1: y > 0)."""
    n = modes.n_complex.sizes["mode_index"]
    fields = [_fields(modes, m, f) for m in range(n)]
    _, y, z = fields[0]
    da = np.gradient(y)[:, None] * np.gradient(z)[None, :]
    halves = [(y < 0)[:, None], (y > 0)[:, None]]
    amps = np.zeros((2, n), dtype=complex)
    for k, mask in enumerate(halves):
        # local mode: the port mode with the most power in this half, cut to this half
        powers = [np.real(_cross({c: v * mask for c, v in fm.items()}, {c: v * mask for c, v in fm.items()}, da))
                  for fm, _, _ in fields]
        best = fields[int(np.argmax(powers))][0]
        loc = {c: v * mask for c, v in best.items()}
        p_loc = np.real(_cross(loc, loc, da))
        for m, (fm, _, _) in enumerate(fields):
            amps[k, m] = _cross(fm, loc, da) / np.sqrt(p_loc * np.real(_cross(fm, fm, da)))
    return amps


def local_transmission(data) -> pd.DataFrame:
    """Bar / cross power from the bottom-left input, per wavelength and straight length."""
    p1, p2 = data.port_modes_tuple
    s21 = data.smatrix.S21                       # port 1 -> port 2
    rows = []
    for fi, wl in enumerate(WAVELENGTHS):
        a_in = local_amplitudes(p1, fi)           # (arm, mode) at the input port
        a_out = local_amplitudes(p2, fi)          # (arm, mode) at the output port
        for si, scale in enumerate(SCALES):
            s = np.asarray(s21.isel(f=fi, sweep_index=si).transpose("mode_index_out", "mode_index_in").values)
            c_in = np.conj(a_in[0])              # bottom arm in, expanded in port modes
            d_out = s @ c_in                     # port-2 mode amplitudes
            b = a_out @ d_out                    # local arm amplitudes at the output
            bar, cross = abs(b[0]) ** 2, abs(b[1]) ** 2
            rows.append(dict(wavelength_nm=wl * 1e3, scale=scale, straight_length_um=scale * C["dc_length"],
                             bar=bar, cross=cross, cross_ratio=cross / (bar + cross),
                             excess_loss_db=-10 * np.log10(bar + cross)))
    return pd.DataFrame(rows)


def check_basis() -> None:
    """Local test: modes of two guides 20 um apart (degenerate) -> each mode is ~50/50 or
    ~100/0 on the arms, and the amplitudes of each mode add up to ~1 in power."""
    sep, w = C["dc_port_separation"], C["wg_width"]
    gap = sep - w
    # coarse mesh (fine lateral cells only over the bottom arm): this only tests the
    # bookkeeping of the conversion, not the indices
    ms = sc.mode_solver(sc.coupled_pair(gap), num_modes=2, span_y=sep + w + 2 * MARGIN,
                        core_width=sep + w, mesh_span_y=4.0, min_steps_per_wvl=8,
                        target_neff=C["wg_neff"])
    d = ms.solve()
    a = local_amplitudes(d, 0)
    print("power of each port mode on the bottom / top arm:")
    print(np.round(np.abs(a) ** 2, 4))
    print("sum per mode:", np.round((np.abs(a) ** 2).sum(axis=0), 4))


def diagnose(data) -> None:
    """Print what is needed to find where the power goes (no cloud cost)."""
    sm = data.smatrix
    print("smatrix S21 dims:", sm.S21.dims, sm.S21.shape)
    p1, p2 = data.port_modes_tuple
    print("port mode Ey dims:", p1.Ey.dims, p1.Ey.shape)
    fi = WAVELENGTHS.index(0.928)
    si = int(np.argmin(np.abs(SCALES - 1.0)))
    for name, pm in (("port 1", p1), ("port 2", p2)):
        neff = np.asarray(pm.n_complex.isel(f=fi).values).ravel()
        tef = []
        for m in range(len(neff)):
            fm, _, _ = _fields(pm, m, fi)
            ey, ez = np.sum(np.abs(fm["Ey"]) ** 2), np.sum(np.abs(fm["Ez"]) ** 2)
            tef.append(ey / (ey + ez))
        a = local_amplitudes(pm, fi)
        print(f"{name}: n_eff", np.round(neff, 5), " TE fraction", np.round(tef, 3))
        print(f"{name}: |a|^2 (rows: bottom arm, top arm; columns: port modes)")
        print(np.round(np.abs(a) ** 2, 4))
    for key in ("S21", "S12", "S11"):
        if hasattr(sm, key):
            m = np.asarray(getattr(sm, key).isel(f=fi, sweep_index=si)
                           .transpose("mode_index_out", "mode_index_in").values)
            print(f"|{key}|^2 at 928 nm, nominal length (rows out, columns in):")
            print(np.round(np.abs(m) ** 2, 4))
            print("  column sums:", np.round((np.abs(m) ** 2).sum(axis=0), 4))


# ----------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------
def analyse(data) -> pd.DataFrame:
    df = local_transmission(data)
    df.to_csv(OUT / "dc_eme.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for wl, g in df.groupby("wavelength_nm"):
        ax[0].plot(g.straight_length_um, g.cross_ratio, "o-", ms=3, label=f"{wl:.0f} nm")
        ax[1].plot(g.straight_length_um, g.excess_loss_db, "o-", ms=3, label=f"{wl:.0f} nm")
        # length where cross = 50 %, from the closest crossing
        x, y = g.straight_length_um.to_numpy(), g.cross_ratio.to_numpy()
        i = np.flatnonzero(np.diff(np.sign(y - 0.5)))
        if i.size:
            j = i[0]
            l50 = x[j] + (0.5 - y[j]) * (x[j + 1] - x[j]) / (y[j + 1] - y[j])
            print(f"{wl:.0f} nm: 50:50 at straight length {l50:.1f} um "
                  f"(design {C['dc_length']:g} um); cross at design length "
                  f"{np.interp(C['dc_length'], x, y):.3f}")
    ax[0].axhline(0.5, color="gray", ls=":", lw=1)
    ax[0].axvline(C["dc_length"], color="k", ls=":", lw=0.8)
    ax[0].set(xlabel="Straight coupled length (µm)", ylabel="Cross / (bar + cross)", title="Split ratio (EME, S-bends included)")
    ax[1].set(xlabel="Straight coupled length (µm)", ylabel="Excess loss (dB)", title="Excess loss")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "dc_eme.png", dpi=150)
    plt.close(fig)
    print(df[df.scale == 1.0].round(4).to_string(index=False))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimate", action="store_true", help="upload and print the cost estimate only")
    ap.add_argument("--from-file", action="store_true", help="analyse dc_eme/dc_eme.hdf5 from an earlier run")
    ap.add_argument("--diagnose", action="store_true", help="print S-matrix and port-mode details from dc_eme.hdf5")
    ap.add_argument("--check-basis", action="store_true", help="local test of the arm-basis conversion")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.diagnose:
        diagnose(sc.td.EMESimulationData.from_file(str(OUT / "dc_eme.hdf5")))
    elif args.check_basis:
        check_basis()
    elif args.from_file:
        analyse(sc.td.EMESimulationData.from_file(str(OUT / "dc_eme.hdf5")))
    else:
        from tidy3d import web

        sim = eme_sim()
        job = web.Job(simulation=sim, task_name="sin_dc_eme", folder_name="pdk_demo_sin_dc", verbose=True)
        print(f"estimated maximum cost: {web.estimate_cost(job.task_id):.3f} FlexCredits")
        if args.estimate:
            web.delete(job.task_id)
        else:
            data = job.run(path=str(OUT / "dc_eme.hdf5"))
            print(f"billed cost: {web.real_cost(job.task_id):.3f} FlexCredits")
            analyse(data)
