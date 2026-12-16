"""
Directional coupler (50/50) in Tidy3D: verify the pre-optimised candidates.

Same geometry as simulations/dc_fdtd.py (Lumerical): 600 nm x-cut LN, 400 nm ridge on a 200 nm slab,
70 deg sidewalls, 4.7 um BOX, 1.6 um oxide cladding, base width 1.0 um, S-bends out to a port
separation of 4.0 um. TE0 is launched in the bottom-left arm; the power in TE0 of the bottom-right
(through) and top-right (cross) arms is read with mode monitors.

    python dc_tidy3d.py check        # offline: builds the 3 simulations, prints grid size (no account needed)
    python dc_tidy3d.py modecheck    # tiny cloud mode solve: TE0 n_eff at the port must be ~1.856 (FEM / Lumerical FDE)
    python dc_tidy3d.py estimate     # upload + print the cost of each run, runs NOTHING
    python dc_tidy3d.py run          # run all candidates as one batch, save csv + png
    python dc_tidy3d.py plot         # re-plot from the saved csv

Needs:  pip install tidy3d   and   tidy3d configure --apikey=YOUR_KEY
LN is non-dispersive (index fixed at 1550 nm, as in the Lumerical model), anisotropic:
x = propagation (crystal Y), y = lateral (crystal Z), z = vertical (crystal X) -> diag [n_o, n_e, n_o].
"""
import sys
import numpy as np
import tidy3d as td
from tidy3d import web

# ---------------- geometry (um) ----------------
FILM_T, RIDGE_H, BOX_T, CLAD_T = 0.6, 0.4, 4.7, 1.6
SLAB_T = FILM_T - RIDGE_H
WG_BASE = 1.0
ANGLE_DEG = 70.0                      # from the slab surface
PORT_SEP = 4.0
LEAD = 3.0
N_O, N_E = 2.2105, 2.1338             # LN at 1550 nm (Sellmeier)
N_SIO2 = 1.444
Y_PAD, Z_MIN, Z_MAX = 2.5, -1.0, FILM_T + 0.9

# (name, gap, coupled length L, S-bend length S, skew p). p = 1 is the sine S-bend of the PDK cell.
CANDIDATES = [
    ("A_current_g0.40", 0.40, 21.0, 20.0, 1.0),
    ("B_opt_g0.40",     0.40, 23.2, 18.3, 0.795),
    ("C_opt_g0.30",     0.30, 13.4, 18.9, 0.777),
]

# ---------------- simulation settings ----------------
WL0, WL_MIN, WL_MAX, N_FREQ = 1.55, 1.52, 1.58, 13
DL = (0.03, 0.03, 0.02)               # grid in the guide region (same as the Lumerical model); check with `modecheck`
RUN_TIME = 2.5e-12
SHUTOFF = 1e-5


def smooth_s(t):
    return t - np.sin(2 * np.pi * t) / (2 * np.pi)


def shape(t, p):
    t = np.clip(t, 0.0, 1.0)
    if p == 1.0:
        return smooth_s(t)
    tp = t ** p
    return smooth_s(tp / (tp + (1 - t) ** p + 1e-300))


def arm_y(x, sign, gap, length, s_len, p):
    """Centreline of one arm; sign = +1 top, -1 bottom."""
    d_c = WG_BASE + gap
    t = np.clip((np.abs(x) - length / 2) / s_len, 0, 1)
    return sign * (d_c / 2 + (PORT_SEP - d_c) / 2 * shape(t, p))


def arm_polygon(sign, x_end, gap, length, s_len, p, step=0.5):
    # coarse vertices (0.5 um) keep the sidewall-angle extrusion well conditioned; the S-bend radius is >= 50 um
    x = np.unique(np.concatenate([np.arange(-x_end, x_end, step), [x_end],
                                  [-length / 2, length / 2]]))
    y = arm_y(x, sign, gap, length, s_len, p)
    dy = np.gradient(y, x)
    nx, ny = -dy, np.ones_like(dy)
    nrm = np.hypot(nx, ny)
    nx, ny = nx / nrm, ny / nrm
    h = WG_BASE / 2                   # polygon is the BASE outline (reference plane = bottom)
    up = np.column_stack([x + h * nx, y + h * ny])
    lo = np.column_stack([x - h * nx, y - h * ny])
    return np.vstack([lo, up[::-1]])


def build(name, gap, length, s_len, p):
    x_end = length / 2 + s_len + LEAD
    y_half = PORT_SEP / 2 + WG_BASE / 2 + Y_PAD
    x_p = x_end - 0.8                 # port planes, like the Lumerical model
    zc = FILM_T / 2

    ln = td.AnisotropicMedium(xx=td.Medium(permittivity=N_O ** 2),
                              yy=td.Medium(permittivity=N_E ** 2),
                              zz=td.Medium(permittivity=N_O ** 2))
    sio2 = td.Medium(permittivity=N_SIO2 ** 2)
    big = 1e3
    xs = x_end + 1.0                  # structures run through the PML

    structs = [
        td.Structure(geometry=td.Box(center=(0, 0, -BOX_T / 2), size=(big, big, BOX_T)), medium=sio2),
        td.Structure(geometry=td.Box(center=(0, 0, FILM_T + CLAD_T / 2), size=(big, big, CLAD_T)), medium=sio2),
        td.Structure(geometry=td.Box(center=(0, 0, SLAB_T / 2), size=(2 * xs, big, SLAB_T)), medium=ln),
    ]
    # tidy3d: sidewall_angle is measured from the vertical; positive = narrower at the top
    for sign in (+1, -1):
        structs.append(td.Structure(
            geometry=td.PolySlab(vertices=arm_polygon(sign, xs, gap, length, s_len, p),
                                 axis=2, slab_bounds=(SLAB_T, FILM_T), reference_plane="bottom",
                                 sidewall_angle=np.radians(90.0 - ANGLE_DEG)),
            medium=ln))
    # film outside the slab region is already covered by the slab; BOX/cladding boxes are
    # drawn first so later structures override them.

    fwidth = 0.5 * (td.C_0 / WL_MIN - td.C_0 / WL_MAX)
    f0 = td.C_0 / WL0
    freqs = list(np.linspace(td.C_0 / WL_MAX, td.C_0 / WL_MIN, N_FREQ))
    mode_spec = td.ModeSpec(num_modes=2, target_neff=1.86,
                            sort_spec=td.ModeSortSpec(filter_key="TE_fraction", filter_reference=0.5,
                                                      filter_order="over", sort_key="n_eff", sort_order="descending"))   # TE0 first (TM0 is near-degenerate)
    port_size = (0, 3.0, 1.8)

    src = td.ModeSource(center=(-x_p, -PORT_SEP / 2, zc), size=port_size, direction="+",
                        source_time=td.GaussianPulse(freq0=f0, fwidth=fwidth),
                        mode_spec=mode_spec, mode_index=0, name="src")
    mons = [
        td.ModeMonitor(center=(x_p, -PORT_SEP / 2, zc), size=port_size, freqs=freqs,
                       mode_spec=mode_spec, name="through"),
        td.ModeMonitor(center=(x_p, +PORT_SEP / 2, zc), size=port_size, freqs=freqs,
                       mode_spec=mode_spec, name="cross"),
        td.FieldMonitor(center=(0, 0, zc), size=(2 * x_end, 2 * y_half, 0), freqs=[f0], name="field_xy"),
    ]
    refine = td.MeshOverrideStructure(
        geometry=td.Box(center=(0, 0, FILM_T / 2), size=(2 * xs, 2 * y_half - 1.0, FILM_T + 0.2)),
        dl=DL, enforce=True)
    sim = td.Simulation(
        center=(0, 0, (Z_MIN + Z_MAX) / 2),
        size=(2 * x_end, 2 * y_half, Z_MAX - Z_MIN),
        grid_spec=td.GridSpec.auto(min_steps_per_wvl=14, wavelength=WL0, override_structures=[refine]),
        structures=structs, sources=[src], monitors=mons,
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
        run_time=RUN_TIME, shutoff=SHUTOFF, medium=sio2)
    return sim


def sims():
    return {c[0]: build(*c) for c in CANDIDATES}


def check_geometry():
    """Offline sanity checks: ridge width at base/top and grid size."""
    for name, sim in sims().items():
        ridge = sim.structures[3].geometry
        top = ridge.intersections_plane(z=FILM_T - 1e-4)
        base = ridge.intersections_plane(z=SLAB_T + 1e-4)
        wb = base[0].bounds[3] - base[0].bounds[1] if base else None
        wt = top[0].bounds[3] - top[0].bounds[1] if top else None
        # width of the arm cross-section near the port plane: compare to 1.0 base and 1.0 - 2*0.4/tan(70)
        print(f"{name}: grid cells ~ {np.prod(sim.grid.num_cells)/1e6:.1f} M, "
              f"size {sim.size}, ridge bbox height at base {wb}, at top {wt}")


def modecheck():
    """Cloud mode solve of the input port (cheap). Expect TE0 n_eff ~ 1.856, TM0 ~ 1.858 at 1550 nm."""
    from tidy3d.plugins.mode import ModeSolver
    from tidy3d.plugins.mode.web import run as run_mode
    sim = build(*CANDIDATES[0])
    src = sim.sources[0]
    ms = ModeSolver(simulation=sim, plane=td.Box(center=src.center, size=src.size),
                    mode_spec=src.mode_spec, freqs=[td.C_0 / WL0])
    r = run_mode(ms)
    print("n_eff:", np.real(r.n_eff.values), " TE fraction:", r.pol_fraction.te.values)


def estimate():
    for name, sim in sims().items():
        tid = web.upload(sim, task_name=name, verbose=False)
        print(f"{name}: task {tid}, estimated cost {web.estimate_cost(tid):.2f} FC")


def run():
    batch = web.Batch(simulations=sims(), verbose=True)
    data = batch.run(path_dir="dc_tidy3d")
    import pandas as pd
    rows = []
    for name, sd in data.items():
        thr = np.abs(sd["through"].amps.sel(direction="+", mode_index=0).values) ** 2
        crs = np.abs(sd["cross"].amps.sel(direction="+", mode_index=0).values) ** 2
        wl = td.C_0 / np.array(sd["through"].amps.f)
        for w, a, b in zip(wl, thr, crs):
            rows.append(dict(design=name, wl_nm=w * 1e3, T_through=a, T_cross=b,
                             split_cross=b / (a + b), excess_loss_dB=-10 * np.log10(a + b)))
    df = pd.DataFrame(rows).sort_values(["design", "wl_nm"])
    df.to_csv("dc_tidy3d_results.csv", index=False)
    print(df.groupby("design").agg(split_min=("split_cross", "min"), split_max=("split_cross", "max"),
                                   loss_max_dB=("excess_loss_dB", "max")))
    plot()


def plot():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv("dc_tidy3d_results.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, d in df.groupby("design"):
        ax.plot(d.wl_nm, d.split_cross, marker="o", ms=3, label=name)
    ax.axhline(0.5, color="k", lw=0.6, ls="--")
    ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("cross / (cross + through)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("dc_tidy3d_split.png", dpi=200)
    print("saved dc_tidy3d_split.png")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": check_geometry, "modecheck": modecheck, "estimate": estimate, "run": run, "plot": plot}[cmd]()