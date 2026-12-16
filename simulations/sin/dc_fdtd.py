"""
Task 11: the 50:50 directional coupler with 3D FDTD (Tidy3D, cloud), S-bends included.

Why FDTD and only part of the coupler: EME with uniform cells turns the S-bends into a
staircase of lateral jumps, which loses most of the light (dc_eme.py; see its results).
FDTD follows the curved arms exactly. The arms stop exchanging light once they are far
apart: at a 4 um gap the supermode splitting is ~1e-7, so the S-bends beyond that point add
nothing. The simulation therefore covers the straight section plus each S-bend down to a
4 um gap (about 30 um of each), in a window ~10 um wide.

At those planes the arms are tilted by ~6.5 deg, so the source and the output monitors use
angled mode planes (ModeSpec angle_theta / angle_phi).

Outputs (simulations/sin/dc_fdtd/):
    dc_fdtd_L<length>.csv   bar, cross, split ratio, excess loss vs wavelength (908-948 nm)
    dc_fdtd_L<length>.png   spectra and |E|^2 in the plane between the stripes at 928 nm
At 928 nm it also prints the coupling contributed by the S-bends, as an equivalent straight
length (task 10 predicted 12.6 um each), and the straight length that gives 50:50. These two
use the task 10 supermode splitting for the straight section, so any FDTD-vs-mode-solver
difference in that splitting is counted as S-bend coupling.

Run from the repository root (needs your Tidy3D API key, uses FlexCredits):
    uv run --group sim python -m simulations.sin.dc_fdtd --test-launch --estimate
    uv run --group sim python -m simulations.sin.dc_fdtd --test-launch     # cheap check of the angled source
    uv run --group sim python -m simulations.sin.dc_fdtd --estimate
    uv run --group sim python -m simulations.sin.dc_fdtd                   # the coupler
    uv run --group sim python -m simulations.sin.dc_fdtd --from-file       # re-analyse saved data
Options: --length (straight length, default from constants), --check (local checks only).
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

OUT = Path(__file__).with_name("dc_fdtd")
C = sc.CONSTANTS
td = sc.td

GAP_CUT = 4.0          # um: simulate the S-bends down to this edge-to-edge gap
X_PAD = 1.5            # um of domain beyond the source / monitor planes
Y_MARGIN = 2.0         # um of cladding beside the outer arm edges
Z_HALF = 2.0           # um: domain is +-Z_HALF in z
PLANE_Y = 4.5          # um: lateral size of each mode plane (one arm only)
PLANE_Z = 3.5
WL_MIN, WL_MAX, N_WL = 0.908, 0.948, 21
TEST_LENGTH = 20.0     # um of arm after the source in the launch test


# ----------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------
def coupler(length: float):
    from pdk.sin import pdk  # noqa: F401  (activates the PDK)
    from pdk.sin.cells.directional_coupler import arm_centerline, directional_coupler

    c = directional_coupler(length=length)
    polys = c.get_polygons_points(layers=("WG",))
    polys = list(polys.values())[0] if isinstance(polys, dict) else polys
    polys = [np.asarray(p, dtype=float) for p in polys]
    args = (C["dc_gap"], length, C["dc_port_separation"], C["dc_s_bend_length"], C["wg_width"])
    top = arm_centerline(+1, *args, npoints=4001)
    return polys, top, float(c.info["total_length"])


def cut_planes(top: np.ndarray, x_end: float):
    """x of the input plane (gap = GAP_CUT on the first S-bend), the arm centre |y| and the
    arm tilt there. The output plane is its mirror image about the coupler centre."""
    y_cut = (C["wg_width"] + GAP_CUT) / 2
    x, y = top[:, 0], top[:, 1]
    first = x <= C["dc_s_bend_length"]
    xf, yf = x[first], y[first]                       # y decreases from port to coupler
    x_in = float(np.interp(-y_cut, -yf, xf))
    slope = float(np.interp(x_in, xf, np.gradient(yf, xf)))   # top arm: negative on the way in
    return x_in, x_end - x_in, y_cut, abs(np.arctan(slope))


def arm_y(top: np.ndarray, x0: float, sign: int) -> float:
    return sign * float(np.interp(x0, top[:, 0], top[:, 1]))


def arm_tilt(top: np.ndarray, x0: float) -> float:
    return abs(float(np.arctan(np.interp(x0, top[:, 0], np.gradient(top[:, 1], top[:, 0])))))


def z_grid() -> td.CustomGridBoundaries:
    """z cell edges on both faces of both stripes: 4 cells per stripe, 8 in the oxide gap
    between them, then growing by 1.2x up to 60 nm. Mirror-symmetric about z = 0."""
    (_, z_lo_in), (z_hi_in, z_hi_out) = sc.stripe_z()   # (-0.19, -0.125), (0.125, 0.19)
    zs = list(np.linspace(0, z_hi_in, 9)) + list(np.linspace(z_hi_in, z_hi_out, 5)[1:])
    dz = zs[-1] - zs[-2]
    while zs[-1] < Z_HALF - 1e-9:
        dz = min(dz * 1.2, 0.06)
        zs.append(min(zs[-1] + dz, Z_HALF))
    zs = np.array(zs)
    return td.CustomGridBoundaries(coords=list(np.concatenate([-zs[:0:-1], zs])))


def structures(polys, x_lo: float, x_hi: float):
    out = []
    for z0, z1 in sc.stripe_z():
        for p in polys:
            out.append(td.Structure(geometry=td.PolySlab(vertices=p, slab_bounds=(z0, z1), axis=2), medium=sc.SIN))
    return out


def mode_spec(theta: float, phi: float) -> td.ModeSpec:
    return td.ModeSpec(num_modes=1, target_neff=C["wg_neff"], angle_theta=theta, angle_phi=phi)


# ----------------------------------------------------------------------------------
# Simulations
# ----------------------------------------------------------------------------------
def fdtd_sim(length: float, test_launch: bool = False) -> td.Simulation:
    polys, top, x_end = coupler(length)
    x_in, x_out, y_cut, _ = cut_planes(top, x_end)
    w = C["wg_width"]

    # Bottom arm at the input moves towards +y (phi = 0); at the output the bottom arm moves
    # towards -y (phi = pi) and the top arm towards +y (phi = 0).
    th_in = arm_tilt(top, x_in)
    src = td.ModeSource(
        center=(x_in, arm_y(top, x_in, -1), 0), size=(0, PLANE_Y, PLANE_Z), direction="+",
        mode_spec=mode_spec(th_in, 0.0), mode_index=0,
        source_time=td.GaussianPulse(freq0=sc.freq(), fwidth=sc.freq() / 12),
    )
    freqs = list(td.C_0 / np.linspace(WL_MIN, WL_MAX, N_WL))
    if test_launch:
        # only the bottom arm, from the source plane to TEST_LENGTH further on
        bottom = [p for p in polys if p[:, 1].mean() < 0]
        x_mon = x_in + TEST_LENGTH
        monitors = [td.ModeMonitor(center=(x_mon, arm_y(top, x_mon, -1), 0), size=(0, PLANE_Y, PLANE_Z),
                                   freqs=freqs, mode_spec=mode_spec(arm_tilt(top, x_mon), 0.0), name="bar")]
        polys, x_lo, x_hi = bottom, x_in - X_PAD, x_mon + X_PAD
        y_lo = arm_y(top, x_lo, -1) - w / 2 - Y_MARGIN - 0.5
        y_hi = arm_y(top, x_hi, -1) + w / 2 + Y_MARGIN + 0.5
    else:
        th_out = arm_tilt(top, x_out)
        monitors = [
            td.ModeMonitor(center=(x_out, arm_y(top, x_out, -1), 0), size=(0, PLANE_Y, PLANE_Z), freqs=freqs,
                           mode_spec=mode_spec(th_out, np.pi), name="bar"),
            td.ModeMonitor(center=(x_out, arm_y(top, x_out, +1), 0), size=(0, PLANE_Y, PLANE_Z), freqs=freqs,
                           mode_spec=mode_spec(th_out, 0.0), name="cross"),
            td.FieldMonitor(center=(x_end / 2, 0, 0), size=(td.inf, td.inf, 0), freqs=[sc.freq()],
                            fields=["Ex", "Ey"], interval_space=(4, 2, 1), name="field"),
        ]
        x_lo, x_hi = x_in - X_PAD, x_out + X_PAD
        y_hi = arm_y(top, x_lo, +1) + w / 2 + Y_MARGIN + 0.3
        y_lo = -y_hi

    path = x_hi - x_lo
    fwidth = sc.freq() / 12
    run_time = 1.3 * path * C["wg_ng"] / td.C_0 + 12 / fwidth     # transit + pulse; shutoff ends it early
    return td.Simulation(
        center=((x_lo + x_hi) / 2, (y_lo + y_hi) / 2, 0), size=(x_hi - x_lo, y_hi - y_lo, 2 * Z_HALF),
        medium=sc.SIO2, structures=structures(polys, x_lo, x_hi), sources=[src], monitors=monitors,
        run_time=run_time,
        symmetry=(0, 0, 1),   # stack is mirror-symmetric in z; TE0 has even in-plane E
        grid_spec=td.GridSpec(
            grid_x=td.AutoGrid(min_steps_per_wvl=12),
            grid_y=td.AutoGrid(min_steps_per_wvl=12),
            grid_z=z_grid(),
            wavelength=WL_MIN,
            # 25 nm lateral cells over the arms where they couple (gap < ~2 um)
            override_structures=[td.MeshOverrideStructure(
                geometry=td.Box(center=(0, 0, 0), size=(td.inf, 2 * (w + 1.5), td.inf)), dl=(None, 0.025, None))],
        ),
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
    )


# ----------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------
def task10_dn() -> float:
    df = pd.read_csv(Path(__file__).with_name("dc_supermodes") / "dc_supermodes.csv")
    return float(np.exp(np.interp(C["dc_gap"], df.gap_um, np.log(df.dn))))


def analyse(data, length: float, test_launch: bool) -> pd.DataFrame:
    def power(name):
        a = data[name].amps.sel(direction="+", mode_index=0)
        return td.C_0 / np.asarray(a.f), np.abs(np.asarray(a.values)) ** 2

    wls, bar = power("bar")
    if test_launch:
        df = pd.DataFrame(dict(wavelength_nm=wls * 1e3, transmission=bar, loss_db=-10 * np.log10(bar)))
        df.to_csv(OUT / "launch_test.csv", index=False)
        print(df.round(4).to_string(index=False))
        print("expected: transmission close to 1 (a wrong launch angle would lose most of the light)")
        return df

    _, cross = power("cross")
    df = pd.DataFrame(dict(wavelength_nm=wls * 1e3, bar=bar, cross=cross, cross_ratio=cross / (bar + cross),
                           excess_loss_db=-10 * np.log10(bar + cross))).sort_values("wavelength_nm")
    tag = f"L{length:g}"
    df.to_csv(OUT / f"dc_fdtd_{tag}.csv", index=False)

    # at 928 nm: coupling phase phi (cross = sin^2 phi), S-bend equivalent length, 50:50 length
    wl0 = C["wavelength"]
    r0 = float(np.interp(wl0 * 1e3, df.wavelength_nm, df.cross_ratio))
    phi = np.arcsin(np.sqrt(r0))
    dn = task10_dn()
    k = np.pi * dn / wl0                      # coupling phase per um of straight section
    l_eq = (phi / k - length) / 2
    l_50 = np.pi / 4 / k - 2 * l_eq
    print(df.round(4).to_string(index=False))
    print(f"\n928 nm: cross ratio {r0:.4f}, excess loss "
          f"{np.interp(wl0 * 1e3, df.wavelength_nm, df.excess_loss_db):.3f} dB")
    print(f"S-bend coupling: {l_eq:.1f} um equivalent straight length each (task 10: 12.6 um)")
    print(f"straight length for 50:50: {l_50:.1f} um (current design {length:g} um)")

    fig = plt.figure(figsize=(12, 7))
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(df.wavelength_nm, df.bar, label="bar")
    ax1.plot(df.wavelength_nm, df.cross, label="cross")
    ax1.axhline(0.5, color="gray", ls=":", lw=1)
    ax1.axvline(wl0 * 1e3, color="k", ls=":", lw=0.8)
    ax1.set(xlabel="Wavelength (nm)", ylabel="Power", title=f"Directional coupler, straight {length:g} µm (3D FDTD)")
    ax1.legend()
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(df.wavelength_nm, df.excess_loss_db)
    ax2.set(xlabel="Wavelength (nm)", ylabel="Excess loss (dB)", title="Excess loss")
    ax3 = fig.add_subplot(2, 1, 2)
    f = data["field"]
    e2 = sum(np.abs(np.squeeze(np.asarray(getattr(f, c).values))) ** 2 for c in ("Ex", "Ey"))
    ax3.pcolormesh(np.asarray(f.Ex.x), np.asarray(f.Ex.y), e2.T, shading="auto", cmap="magma")
    ax3.set(xlabel="x (µm)", ylabel="y (µm)", title="|E|² at 928 nm, plane between the stripes")
    fig.tight_layout()
    fig.savefig(OUT / f"dc_fdtd_{tag}.png", dpi=150)
    plt.close(fig)
    return df


# ----------------------------------------------------------------------------------
# Local checks (no cloud)
# ----------------------------------------------------------------------------------
def check(length: float) -> None:
    from tidy3d.plugins.mode import ModeSolver

    polys, top, x_end = coupler(length)
    x_in, x_out, y_cut, tilt = cut_planes(top, x_end)
    print(f"planes at x = {x_in:.2f} and {x_out:.2f} um, arms at |y| = {y_cut:.2f} um, "
          f"tilt {np.degrees(tilt):.2f} deg")
    for test in (True, False):
        sim = fdtd_sim(length, test)
        print(f"{'launch test' if test else 'coupler'}: size {np.round(sim.size, 1)}, "
              f"{sim.num_cells / 1e6:.1f} M cells, {sim.num_time_steps} time steps")
    # mode at the angled source plane: should be the TE0 of one arm, n_eff ~ wg_neff
    src = sim.sources[0]
    ms = ModeSolver(simulation=sim, plane=td.Box(center=src.center, size=src.size),
                    mode_spec=src.mode_spec, freqs=[sc.freq()])
    try:
        d = ms.solve()
    except NotImplementedError:
        print("source mode: angled mode solves need tidy3d-extras or the cloud; skipped locally")
        return
    ey = np.abs(np.squeeze(np.asarray(d.Ey.isel(mode_index=0, f=0).values))) ** 2
    y = np.asarray(d.Ey.y)
    print(f"source mode: n_eff {complex(d.n_complex.isel(mode_index=0, f=0).values):.5f}, "
          f"TE fraction {sc.te_fraction(d):.3f}, |Ey|^2 centroid y = "
          f"{(ey.sum(axis=1) * y).sum() / ey.sum():.3f} um (arm centre {arm_y(top, x_in, -1):.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--length", type=float, default=C["dc_length"], help="straight coupled length (um)")
    ap.add_argument("--test-launch", action="store_true", help="one arm only: checks the angled source")
    ap.add_argument("--estimate", action="store_true", help="upload and print the cost estimate only")
    ap.add_argument("--from-file", action="store_true", help="analyse the saved .hdf5 of an earlier run")
    ap.add_argument("--check", action="store_true", help="local checks only (no cloud)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    name = "launch_test" if args.test_launch else f"dc_fdtd_L{args.length:g}"
    path = OUT / f"{name}.hdf5"
    if args.check:
        check(args.length)
    elif args.from_file:
        analyse(td.SimulationData.from_file(str(path)), args.length, args.test_launch)
    else:
        from tidy3d import web

        sim = fdtd_sim(args.length, args.test_launch)
        print(f"{name}: {sim.num_cells / 1e6:.1f} M cells, {sim.num_time_steps} time steps")
        job = web.Job(simulation=sim, task_name=f"sin_{name}", folder_name="pdk_demo_sin_dc", verbose=True)
        print(f"estimated maximum cost: {web.estimate_cost(job.task_id):.3f} FlexCredits")
        if args.estimate:
            web.delete(job.task_id)
        else:
            data = job.run(path=str(path))
            print(f"billed cost: {web.real_cost(job.task_id):.3f} FlexCredits")
            analyse(data, args.length, args.test_launch)
