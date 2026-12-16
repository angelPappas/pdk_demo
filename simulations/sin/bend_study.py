"""
Task 8: bends of the SiN double-stripe waveguide at 928 nm (TE0).

Part 1, bend modes (mode solver, cheap):
    For each radius R, the TE0 mode of the bent waveguide (Tidy3D bend_radius) gives
      - radiation loss of the bend   (Im n_eff; dB per 90 deg = dB/cm x pi R / 2)
      - mismatch loss at a junction  (overlap of the straight and the bent mode: a circular
        bend has two such junctions, an Euler bend ramps the curvature and avoids them)
    All solves share one frozen grid, so the overlaps compare fields on identical points.
    Results: bend_study/bend_modes.csv, bend_modes.png, and the "bend" block of
    wg_model/wg_model.json.

Part 2, 3D FDTD of one 90 deg bend (cloud only, more expensive):
    Circular or Euler bend of radius R with straight leads, TE0 in, TE0 out: transmission
    over 918-938 nm. Checks part 1 and compares Euler with circular.
    Results: bend_study/fdtd_<kind>_R<R>.csv

Bent-mode solving needs either the Tidy3D cloud (--remote) or a local install of the
licensed 'tidy3d-extras' package (pip install "tidy3d[extras]", uses your API key).

Run from the repository root:
    uv run --group sim python -m simulations.sin.bend_study modes --remote --estimate
    uv run --group sim python -m simulations.sin.bend_study modes --remote
    uv run --group sim python -m simulations.sin.bend_study modes --from-files    # re-analyse, no cost
    uv run --group sim python -m simulations.sin.bend_study fdtd --radius 50 --kind euler --estimate
    uv run --group sim python -m simulations.sin.bend_study fdtd --radius 50 --kind euler
    uv run --group sim python -m simulations.sin.bend_study plot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simulations.sin import sin_common as sc

OUT = Path(__file__).with_name("bend_study")
MODEL = Path(__file__).with_name("wg_model") / "wg_model.json"
RADII = [30.0, 40.0, 50.0, 60.0, 75.0, 90.0, 110.0, 130.0, 150.0, 200.0]   # um
SPAN_Y = 16.0          # wider window than for straight guides: the bent mode shifts outwards
TARGET_NEFF = 1.52     # straight guide and FDTD ports: near TE0
# Bends: in the bent frame the cladding index grows towards the outside of the curve, so
# spurious modes trapped at the outer window edge can have n_eff ~ 1.52. Aim at TE0
# (~1.512), ask for several modes and keep the one that best matches the straight TE0.
BEND_TARGET_NEFF = sc.CONSTANTS["wg_neff"]      # 1.5117, straight TE0
BEND_NUM_MODES = 6


# ----------------------------------------------------------------------------------
# Part 1: bend modes
# ----------------------------------------------------------------------------------
def straight_solver():
    return sc.mode_solver(sc.waveguide(), num_modes=2, span_y=SPAN_Y, target_neff=TARGET_NEFF)


def bend_solvers() -> dict:
    """Straight + one solver per radius, all on the straight guide's grid."""
    grid = sc.frozen_grid(straight_solver())
    solvers = {"straight": sc.mode_solver(sc.waveguide(), num_modes=2, span_y=SPAN_Y,
                                          target_neff=TARGET_NEFF, grid_spec=grid)}
    for r in RADII:
        solvers[f"R{r:g}"] = sc.mode_solver(sc.waveguide(), num_modes=BEND_NUM_MODES, span_y=SPAN_Y,
                                            target_neff=BEND_TARGET_NEFF, grid_spec=grid, bend_radius=r)
    return solvers


def fields(data, m: int):
    """Ey, Ez, Hy, Hz of mode m (first frequency) on the (y, z) plane, and cell areas."""
    comp = {c: np.squeeze(getattr(data, c).isel(mode_index=m, f=0).values) for c in ("Ey", "Ez", "Hy", "Hz")}
    y, z = np.asarray(data.Ey.y), np.asarray(data.Ey.z)
    da = np.gradient(y)[:, None] * np.gradient(z)[None, :]
    return comp, da


def overlap(d1, m1: int, d2, m2: int) -> float:
    """Power coupling between two modes on the same grid (1 = identical modes)."""
    f1, da = fields(d1, m1)
    f2, _ = fields(d2, m2)

    def cross(a, b):     # integral of (E_a x H_b*) . x
        return np.sum((a["Ey"] * np.conj(b["Hz"]) - a["Ez"] * np.conj(b["Hy"])) * da)

    return float(np.abs(cross(f1, f2) * cross(f2, f1)) / (np.real(cross(f1, f1)) * np.real(cross(f2, f2))))


def solve_all(solvers: dict, remote: bool, estimate: bool) -> dict | None:
    if not remote:
        return {k: ms.solve() for k, ms in solvers.items()}
    from tidy3d import web

    sims = {k: sc.td.ModeSimulation.from_simulation(ms.simulation, plane=ms.plane,
                                                    mode_spec=ms.mode_spec, freqs=ms.freqs)
            for k, ms in solvers.items()}
    batch = web.Batch(simulations={f"sin_bend_{k}": s for k, s in sims.items()},
                      folder_name="pdk_demo_sin_bends", verbose=True)
    print(f"{len(sims)} mode solves, estimated maximum cost: {batch.estimate_cost():.3f} FlexCredits")
    if estimate:
        batch.delete()
        return None
    rd = OUT / "remote_data"
    old = sorted(rd.glob("*.hdf5"))
    if old:   # keep an earlier run's files apart, so --from-files reads only this run
        keep = rd / f"previous_{len(list(rd.glob('previous_*'))) + 1}"
        keep.mkdir(parents=True)
        for f in old:
            f.rename(keep / f.name)
        print(f"earlier results moved to {keep}")
    res = batch.run(path_dir=str(rd))
    print(f"billed cost: {batch.real_cost():.3f} FlexCredits")
    return {k: res[f"sin_bend_{k}"].modes for k in solvers}


def load_saved() -> dict:
    """Results of an earlier cloud run, read from bend_study/remote_data/ (no new run, no cost)."""
    out = {}
    for f in sorted((OUT / "remote_data").glob("*.hdf5")):
        if f.name == "batch.hdf5":
            continue
        d = sc.td.ModeSimulationData.from_file(str(f))
        r = d.simulation.mode_spec.bend_radius
        out["straight" if r is None else f"R{r:g}"] = d.modes
    if "straight" not in out:
        raise FileNotFoundError(f"no straight-guide result in {OUT / 'remote_data'}")
    print(f"loaded {len(out)} saved results")
    return out


def describe(d) -> str:
    """n_eff, loss and TE fraction of every mode found (for diagnosing a radius)."""
    parts = []
    for m in range(d.n_complex.sizes["mode_index"]):
        n = complex(d.n_complex.isel(f=0, mode_index=m).values)
        parts.append(f"mode {m}: n_eff {n.real:.5f}, {sc.loss_db_per_cm(n):.3g} dB/cm, TE {sc.te_fraction(d, m):.2f}")
    return "; ".join(parts)


def run_modes(remote: bool, estimate: bool, from_files: bool) -> None:
    data = load_saved() if from_files else solve_all(bend_solvers(), remote, estimate)
    if data is None:
        return
    ds = data["straight"]
    ms = sc.te0_index(ds, 0)
    rows = []
    for r in RADII:
        key = f"R{r:g}"
        if key not in data:
            print(f"R = {r:g} um: no result")
            continue
        d = data[key]
        print(f"R = {r:g} um: {describe(d)}")
        # TE0 of the bend = the mode that couples best to the straight TE0
        etas = [overlap(ds, ms, d, k) for k in range(d.n_complex.sizes["mode_index"])]
        m = int(np.argmax(etas))
        eta = etas[m]
        if eta < 0.5:
            print(f"   -> no mode resembling TE0 at R = {r:g} um (best overlap {eta:.2g}); left out")
            rows.append(dict(radius_um=r))
            continue
        n = complex(d.n_complex.isel(f=0, mode_index=m).values)
        loss_cm = sc.loss_db_per_cm(n)
        e2 = np.abs(fields(d, m)[0]["Ey"]) ** 2
        y = np.asarray(d.Ey.y)
        rows.append(dict(
            radius_um=r,
            n_eff=n.real,
            loss_db_cm=loss_cm,
            radiation_db_per_90=loss_cm * np.pi * r / 2 * 1e-4,
            junction_overlap=eta,
            junction_db=-10 * np.log10(eta),
            circular_db_per_90=loss_cm * np.pi * r / 2 * 1e-4 - 2 * 10 * np.log10(eta),
            mode_shift_um=float(y[np.argmax(e2.max(axis=1))]),
            te_fraction=sc.te_fraction(d, m),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bend_modes.csv", index=False)
    print(df.round(5).to_string(index=False))

    good = df.dropna(subset=["n_eff"]) if "n_eff" in df else df.iloc[0:0]
    if MODEL.exists() and len(good):   # store in the waveguide compact model
        model = json.loads(MODEL.read_text())
        model["bend"] = {f"{row.radius_um:g}": dict(neff=row.n_eff, loss_dB_cm=row.loss_db_cm,
                                                    junction_dB=row.junction_db)
                         for row in good.itertuples()}
        MODEL.write_text(json.dumps(model, indent=1))
        print("bend block written to", MODEL)


# ----------------------------------------------------------------------------------
# Part 2: 3D FDTD of one 90 deg bend
# ----------------------------------------------------------------------------------
def bend_polygon(radius: float, kind: str) -> tuple[np.ndarray, tuple[float, float]]:
    """Waveguide polygon (um) of a 90 deg bend from (0, 0) heading +x, turning to +y,
    and the centre of its output end (from the component's output port)."""
    import gdsfactory as gf

    from pdk.sin import pdk  # noqa: F401  (activates the PDK)
    from pdk.sin.cross_sections import wg

    xs = wg(radius=radius, radius_min=min(radius, 1.0))   # test bends may be tighter than the PDK minimum
    if kind == "euler":
        c = gf.components.bend_euler(radius=radius, angle=90, p=0.5, cross_section=xs)
    else:
        c = gf.components.bend_circular(radius=radius, angle=90, cross_section=xs)
    polys = c.get_polygons_points(layers=("WG",))
    pts = list(polys.values())[0][0] if isinstance(polys, dict) else polys[0]
    out = c.ports["o2"].center
    return np.asarray(pts, dtype=float), (float(out[0]), float(out[1]))


def fdtd_sim(radius: float, kind: str, lead: float = 4.0, margin: float = 3.0):
    td = sc.td
    poly, (x_end, y_end) = bend_polygon(radius, kind)
    w = sc.WG_WIDTH
    structs = []
    for z0, z1 in sc.stripe_z():
        structs.append(td.Structure(geometry=td.PolySlab(vertices=poly, slab_bounds=(z0, z1), axis=2), medium=sc.SIN))
        # input lead along -x (centred on y = 0), output lead along +y (centred on x = x_end)
        structs.append(td.Structure(geometry=td.Box.from_bounds((-lead - 10, -w / 2, z0), (0.001, w / 2, z1)), medium=sc.SIN))
        structs.append(td.Structure(geometry=td.Box.from_bounds((x_end - w / 2, y_end - 0.001, z0), (x_end + w / 2, y_end + lead + 10, z1)), medium=sc.SIN))
    xmin, xmax = -lead, x_end + w / 2 + margin
    ymin, ymax = -w / 2 - margin, y_end + lead
    zspan = 5.0
    center = ((xmin + xmax) / 2, (ymin + ymax) / 2, 0.0)
    size = (xmax - xmin, ymax - ymin, zspan)

    f0 = sc.freq()
    wls = np.linspace(0.918, 0.938, 5)
    mode_spec = td.ModeSpec(num_modes=1, target_neff=TARGET_NEFF)
    src = td.ModeSource(center=(xmin + 1.0, 0, 0), size=(0, 6, 4), direction="+", mode_spec=mode_spec,
                        mode_index=0, source_time=td.GaussianPulse(freq0=f0, fwidth=f0 / 20))
    mon = td.ModeMonitor(center=(x_end, ymax - 1.0, 0), size=(6, 0, 4), freqs=list(td.C_0 / wls),
                         mode_spec=mode_spec, name="out")
    path = lead * 2 + (np.pi * radius / 2 if kind == "circular" else 1.2 * np.pi * radius / 2)
    run_time = 1.5 * path * 1.66 / td.C_0 + 10 / (f0 / 20)   # transit + pulse; shutoff ends it early
    zlo, zhi = sc.stripe_z()[0][0], sc.stripe_z()[1][1]
    return td.Simulation(
        center=center, size=size, medium=sc.SIO2, structures=structs, sources=[src], monitors=[mon],
        run_time=run_time,
        symmetry=(0, 0, 1),   # stack is mirror-symmetric in z; TE0 has even in-plane E
        # FDTD on the cloud uses subpixel averaging, so ~20 nm vertical cells (3 per stripe)
        # are enough; 5 nm cells as in the local mode solver would cut the time step 4x.
        grid_spec=td.GridSpec.auto(
            min_steps_per_wvl=10, wavelength=0.918,
            override_structures=[td.MeshOverrideStructure(
                geometry=td.Box.from_bounds((-td.inf, -td.inf, zlo), (td.inf, td.inf, zhi)), dl=(None, None, 0.02))],
        ),
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
    )


def run_fdtd(radius: float, kind: str, estimate: bool) -> None:
    from tidy3d import web

    sim = fdtd_sim(radius, kind)
    print(f"{kind} R = {radius:g} um: {sim.num_cells / 1e6:.0f} M cells, {sim.num_time_steps} time steps")
    name = f"sin_bend_fdtd_{kind}_R{radius:g}"
    job = web.Job(simulation=sim, task_name=name, folder_name="pdk_demo_sin_bends", verbose=True)
    print(f"estimated maximum cost: {web.estimate_cost(job.task_id):.3f} FlexCredits")
    if estimate:
        web.delete(job.task_id)
        return
    data = job.run(path=str(OUT / f"{name}.hdf5"))
    amps = data["out"].amps.sel(direction="+", mode_index=0)
    wls = sc.td.C_0 / np.asarray(amps.f)
    t = np.abs(np.asarray(amps.values)) ** 2
    df = pd.DataFrame(dict(wavelength_nm=wls * 1e3, transmission=t, loss_db=-10 * np.log10(t)))
    df.to_csv(OUT / f"fdtd_{kind}_R{radius:g}.csv", index=False)
    print(df.round(4).to_string(index=False))
    print(f"billed cost: {web.real_cost(job.task_id):.3f} FlexCredits")


# ----------------------------------------------------------------------------------
# Euler bends from the bend-mode results
# ----------------------------------------------------------------------------------
EULER_FOOTPRINTS = [75.0, 90.0, 100.0, 110.0, 130.0, 150.0]


def euler_estimate() -> pd.DataFrame | None:
    """Radiation loss of gdsfactory Euler bends (p = 0.5), integrated along their curvature.

    The curvature of an Euler bend starts at zero, so there is no straight-to-bend junction;
    the loss is the bend-mode radiation (dB/cm, interpolated in log scale between the solved
    radii) summed along the path. Footprint radius R_eff; the tightest radius is ~0.71 R_eff.
    """
    csv = OUT / "bend_modes.csv"
    if not csv.exists():
        return None
    import gdsfactory as gf

    from pdk.sin import pdk  # noqa: F401  (activates the PDK)

    d = pd.read_csv(csv).dropna(subset=["n_eff"])
    r = d.radius_um.to_numpy()
    log_l = np.log(np.clip(d.loss_db_cm.to_numpy(), 1e-14, None))

    def loss_cm(radius):   # beyond the largest solved radius: negligible
        return np.exp(np.interp(radius, r, log_l, left=log_l[0], right=np.log(1e-14)))

    rows = []
    for reff in EULER_FOOTPRINTS:
        pts = gf.path.euler(radius=reff, angle=90, p=0.5, use_eff=True, npoints=4000).points
        seg = np.diff(pts, axis=0)
        ds = np.hypot(seg[:, 0], seg[:, 1])
        theta = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
        r_loc = 1 / np.maximum(np.abs(np.gradient(theta) / ds), 1e-9)
        rows.append(dict(footprint_um=reff, min_radius_um=float(np.percentile(r_loc, 1)),
                         length_um=float(ds.sum()),
                         euler_db_per_90=float(np.sum(loss_cm(r_loc) * ds * 1e-4))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "euler_estimate.csv", index=False)
    return df


# ----------------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------------
def plot() -> None:
    csv = OUT / "bend_modes.csv"
    if not csv.exists():
        return
    df = pd.read_csv(csv).dropna(subset=["n_eff"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].semilogy(df.radius_um, df.radiation_db_per_90.clip(lower=1e-6), "o-", label="radiation (any bend)")
    ax[0].semilogy(df.radius_um, (2 * df.junction_db).clip(lower=1e-6), "s--", label="2 junctions (circular only)")
    ax[0].semilogy(df.radius_um, df.circular_db_per_90.clip(lower=1e-6), "^-", label="circular 90° total")
    for f in sorted(OUT.glob("fdtd_*_R*.csv")):
        kind, r = f.stem.split("_")[1], float(f.stem.split("_R")[1])
        d = pd.read_csv(f)
        ax[0].semilogy([r], [d.loss_db.iloc[len(d) // 2]], "k*" if kind == "euler" else "kx", ms=10,
                       label=f"3D FDTD {kind}")
    eu = euler_estimate()
    if eu is not None:
        ax[0].semilogy(eu.footprint_um, eu.euler_db_per_90.clip(lower=1e-6), "d-", color="purple",
                       label="Euler 90° (x = footprint radius)")
    ax[0].axhline(0.01, color="gray", ls=":", lw=1)
    ax[0].set(xlabel="Bend radius (µm)", ylabel="Loss per 90° bend (dB)", title="TE0 bend loss at 928 nm")
    ax[0].legend(fontsize=8)
    ax[1].plot(df.radius_um, df.mode_shift_um, "o-")
    ax[1].set(xlabel="Bend radius (µm)", ylabel="Mode peak shift outwards (µm)", title="Bent-mode shift")
    fig.tight_layout()
    fig.savefig(OUT / "bend_modes.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    p1 = sub.add_parser("modes", help="bend mode solves for all radii")
    p1.add_argument("--remote", action="store_true", help="run on the Tidy3D cloud (uses FlexCredits)")
    p1.add_argument("--estimate", action="store_true", help="with --remote: cost only, run nothing")
    p1.add_argument("--from-files", action="store_true",
                    help="analyse the results of an earlier cloud run (bend_study/remote_data), no new run")
    p2 = sub.add_parser("fdtd", help="3D FDTD of one 90 deg bend (cloud)")
    p2.add_argument("--radius", type=float, required=True)
    p2.add_argument("--kind", choices=["euler", "circular"], default="euler")
    p2.add_argument("--estimate", action="store_true", help="cost only, run nothing")
    sub.add_parser("plot", help="redraw the figure")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.part == "modes":
        run_modes(args.remote, args.estimate, args.from_files)
    elif args.part == "fdtd":
        run_fdtd(args.radius, args.kind, args.estimate)
    plot()
