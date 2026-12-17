"""
Tasks 17-18: thermo-optic phase shifter (metal heater on top of the cladding).

Reference: QuiX's 12-mode processors use Pt heaters, 1 mm long, ~10 V and ~385 mW for pi
(Taballione et al. 2021, C band); the 940 nm chip averages 310 mW per 2 pi (de Goede 2022).
Neither paper gives the oxide thicknesses, heater width or trenches, so those are studied here.

The heater is millimetres long and the cross-section a few tens of um, so a 2D heat solve of
the cross-section is accurate (end effects aside), and the phase per unit power does not
depend on the heater length:  P_pi = lambda / (2 dn_eff/dP'),  P' = power per unit length.

Steps
  thermal   (cloud, Tidy3D HeatChargeSimulation, steady state): temperature map of the
            cross-section for each case (top cladding, bottom oxide, heater width, trenches).
            Bottom of 100 um of Si held at 300 K; all other outer surfaces adiabatic (the
            top surface loses little to air). The 65 nm SiN stripes are left out of the heat
            model: they are far too thin to change the heat flow.
  phase     (local): the temperature map changes the SiO2 and SiN indices (dn/dT below);
            mode solves on one frozen grid, heated vs unheated, give dn_eff per mW/mm ->
            P_pi, heater temperature, V_pi and current for a Pt heater (heater_length,
            heater_thickness, heater_resistivity from constants), and the temperature at the
            core height vs lateral distance (thermal crosstalk, task 18).
  metal     (local): absorption of the waveguide mode by the Pt heater vs cladding thickness
            (sets the thinnest usable top cladding).

Run from the repository root:
    uv run --group sim python -m simulations.sin.heater metal               # local
    uv run --group sim python -m simulations.sin.heater thermal --estimate  # cloud cost
    uv run --group sim python -m simulations.sin.heater thermal             # cloud run
    uv run --group sim python -m simulations.sin.heater phase               # local, uses the saved maps
    uv run --group sim python -m simulations.sin.heater phase --test        # pipeline check, analytic map
    uv run --group sim python -m simulations.sin.heater thermal-local       # free cross-check (finite volumes)
    uv run --group sim python -m simulations.sin.heater phase --source local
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

OUT = Path(__file__).with_name("heater")
C = sc.CONSTANTS
td = sc.td

# Thermal conductivities, W/(um K) (Tidy3D heat units: um, W, K). Typical thin-film values.
K_SIO2 = 1.38e-6
K_SI = 148e-6
K_PT = 71.6e-6
K_AIR = 0.026e-6
T0 = 300.0
P_LIN = 1e-4            # W/um heating in every case (= 100 mW per mm); results scale linearly
SI_T = 100.0            # um of Si substrate in the model; its bottom is the 300 K heat sink
Y_HALF = 200.0          # um: half-width of the cross-section
TRENCH = dict(offset=10.0, width=10.0)   # um: air trenches beside the waveguide (edge offset from its centre)

HEATER_T = C.get("heater_thickness", 0.15)
HEATER_W = C.get("heater_width", 6.0)

# Cases: top cladding x bottom oxide at the default heater width, then heater width and trenches
CASES = (
    [dict(clad=c, box=b, hw=HEATER_W, trench=False) for c in (3.0, 5.0, 8.0) for b in (4.0, 8.0, 12.0)]
    + [dict(clad=5.0, box=8.0, hw=w, trench=False) for w in (3.0, 10.0)]
    + [dict(clad=5.0, box=8.0, hw=HEATER_W, trench=True)]
)


def case_name(c: dict) -> str:
    return f"clad{c['clad']:g}_box{c['box']:g}_hw{c['hw']:g}" + ("_trench" if c["trench"] else "")


# ----------------------------------------------------------------------------------
# Heat simulation (cloud)
# ----------------------------------------------------------------------------------
def heat_sim(clad: float, box: float, hw: float, trench: bool) -> td.HeatChargeSimulation:
    z_core_top = sc.stripe_z()[1][1]
    z_clad_top = z_core_top + clad
    z_si = sc.core_bottom() - box
    z_min, z_max = z_si - SI_T, z_clad_top + HEATER_T + 1.0   # 1 um of air above the heater

    def solid(k, name):
        return td.MultiPhysicsMedium(heat=td.SolidMedium(conductivity=k), name=name)

    oxide, si, pt, air = solid(K_SIO2, "SiO2"), solid(K_SI, "Si"), solid(K_PT, "Pt"), solid(K_AIR, "air")
    big = 10 * Y_HALF
    structs = [
        td.Structure(geometry=td.Box.from_bounds((-big, -big, z_min - 10), (big, big, z_si)), medium=si, name="substrate"),
        # still air above the cladding (adiabatic top boundary 1 um above the heater)
        td.Structure(geometry=td.Box.from_bounds((-big, -big, z_clad_top), (big, big, z_max + 10)), medium=air, name="air"),
        td.Structure(geometry=td.Box.from_bounds((-big, -hw / 2, z_clad_top), (big, hw / 2, z_clad_top + HEATER_T)),
                     medium=pt, name="heater"),
    ]
    if trench:
        o, w = TRENCH["offset"], TRENCH["width"]
        for s in (-1, 1):
            y0, y1 = sorted((s * o, s * (o + w)))
            structs.append(td.Structure(geometry=td.Box.from_bounds((-big, y0, z_si), (big, y1, z_clad_top)),
                                        medium=air, name=f"trench{'+' if s > 0 else '-'}"))
    return td.HeatChargeSimulation(
        center=(0, 0, (z_min + z_max) / 2), size=(0, 2 * Y_HALF, z_max - z_min),
        medium=oxide, structures=structs,
        sources=[td.HeatSource(structures=["heater"], rate=P_LIN / (hw * HEATER_T))],
        boundary_spec=[
            td.HeatChargeBoundarySpec(placement=td.SimulationBoundary(surfaces=["z-"]),
                                      condition=td.TemperatureBC(temperature=T0)),
            td.HeatChargeBoundarySpec(placement=td.SimulationBoundary(surfaces=["y-", "y+", "z+"]),
                                      condition=td.HeatFluxBC(flux=0)),
        ],
        monitors=[td.TemperatureMonitor(center=(0, 0, (z_min + z_max) / 2), size=(0, td.inf, td.inf),
                                        unstructured=True, name="T")],
        grid_spec=td.DistanceUnstructuredGrid(relative_min_dl=1e-5, dl_interface=0.08, dl_bulk=1.0, distance_interface=0.5,
                                              distance_bulk=6.0, non_refined_structures=["substrate"]),
    )


def run_thermal(estimate: bool) -> None:
    from tidy3d import web

    sims = {case_name(c): heat_sim(**c) for c in CASES}
    batch = web.Batch(simulations=sims, folder_name="pdk_demo_sin_heater", verbose=True)
    print(f"{len(sims)} heat simulations; estimated maximum cost: {batch.estimate_cost():.3f} FlexCredits")
    if estimate:
        batch.delete()
        return
    results = batch.run(path_dir=str(OUT / "batch"))
    for name, data in results.items():
        data.to_file(str(OUT / f"{name}.hdf5"))
    print(f"billed cost: {batch.real_cost():.3f} FlexCredits")


# ----------------------------------------------------------------------------------
# Phase from the temperature map (local)
# ----------------------------------------------------------------------------------
def tri_interpolator(points: np.ndarray, cells: np.ndarray, values: np.ndarray):
    """Function (y, z) -> value on the grid y x z: linear interpolation on a Delaunay
    triangulation of the mesh nodes, nearest node outside it. Built once, then each call is
    vectorised. Tidy3D's own triangles are not used: its mesh repeats nodes along material
    boundaries, which matplotlib rejects as an invalid triangulation; repeated nodes are merged
    here (temperature is continuous, so they carry the same value)."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree

    if points.shape[1] == 3:                                   # keep the two in-plane coordinates
        points = points[:, [k for k in range(3) if np.ptp(points[:, k]) > 0][:2]]
    key = np.round(points, 6)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    vals = np.bincount(inv, weights=values) / np.bincount(inv)
    lin = LinearNDInterpolator(uniq, vals)
    tree = cKDTree(uniq)

    def f(y, z):
        yy, zz = np.meshgrid(np.atleast_1d(y), np.atleast_1d(z), indexing="ij")
        out = lin(yy, zz)
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = vals[tree.query(np.column_stack([yy[bad], zz[bad]]))[1]]
        return np.squeeze(out)

    return f


def load_temperature(name: str):
    """Function (y, z) -> temperature rise over T0 (K), from a saved Tidy3D heat result.
    The heat solver's result lives on a triangle mesh; interpolating it point by point with
    Tidy3D took ~15 min per map, so one interpolator is built from the mesh instead."""
    data = td.HeatChargeSimulationData.from_file(str(OUT / f"{name}.hdf5"))
    t = data["T"].temperature
    pts = np.asarray(t.points.values, dtype=float)
    cells = np.asarray(t.cells.values, dtype=int)
    vals = np.asarray(t.values.values, dtype=float).ravel() - T0
    return tri_interpolator(pts, cells, vals)


def analytic_temperature(clad: float, hw: float):
    """Test map: line source at the heater over a 300 K plane at the substrate (image method).
    Only checks the pipeline; numbers are rough."""
    z_h = sc.stripe_z()[1][1] + clad
    z_si = sc.core_bottom() - C["box_thickness"]

    def dt(y, z):
        yy, zz = np.meshgrid(np.atleast_1d(y), np.atleast_1d(z), indexing="ij")
        r1 = np.hypot(yy, zz - z_h) + hw / 4
        r2 = np.hypot(yy, zz - (2 * z_si - z_h))
        return np.squeeze(P_LIN / (2 * np.pi * K_SIO2) * np.log(r2 / r1))

    return dt


def heated_dneff(dt) -> tuple[float, float, float]:
    """n_eff change for the temperature-rise map dt(y, z); returns (dn_eff, dT at the core,
    mode-weighted dT)."""
    ms0 = sc.mode_solver(sc.waveguide(), num_modes=1, target_neff=C["wg_neff"], with_substrate=False)
    grid = sc.frozen_grid(ms0)
    g = ms0.simulation.grid
    ys, zs = np.asarray(g.centers.y), np.asarray(g.centers.z)
    ys = np.concatenate([[ys[0] - 2.0], ys, [ys[-1] + 2.0]])    # pad: data must cover the boxes below
    zs = np.concatenate([[zs[0] - 2.0], zs, [zs[-1] + 2.0]])
    t_map = np.asarray(dt(ys, zs)).reshape(len(ys), len(zs))
    f = sc.freq()

    def structs(scale):
        out = []
        n_ox, n_sin = sc.index(sc.SIO2), sc.index(sc.SIN)
        bounds = ((-1, ys[0] + 1, zs[0] + 1), (1, ys[-1] - 1, zs[-1] - 1))   # inside the padded data

        def medium(n0, dndt):
            eps = (n0 + dndt * scale * t_map) ** 2
            arr = td.SpatialDataArray(np.stack([eps, eps]), coords=dict(x=[-1.0, 1.0], y=ys, z=zs))
            return td.CustomMedium(permittivity=arr)

        out.append(td.Structure(geometry=td.Box.from_bounds(*bounds), medium=medium(n_ox, sc.DNDT_SIO2)))
        for z0, z1 in sc.stripe_z():
            w = C["wg_width"]
            out.append(td.Structure(geometry=td.Box.from_bounds((-1, -w / 2, z0), (1, w / 2, z1)),
                                    medium=medium(n_sin, sc.DNDT_SIN)))
        return out

    n = []
    for scale in (0.0, 1.0):
        ms = sc.mode_solver(structs(scale), num_modes=1, target_neff=C["wg_neff"], with_substrate=False, grid_spec=grid)
        d = ms.solve()
        n.append(float(d.n_complex.isel(mode_index=0, f=0).values.real))
        if scale == 1.0:
            e2 = sum(np.abs(np.squeeze(np.asarray(getattr(d, c).isel(mode_index=0, f=0).values))) ** 2 for c in ("Ey", "Ez"))
            yy, zz = np.asarray(d.Ey.y), np.asarray(d.Ey.z)
            tw = np.asarray(dt(yy, zz)).reshape(len(yy), len(zz))
            t_mode = float(np.sum(e2 * tw) / np.sum(e2))
    return n[1] - n[0], float(dt(np.array([0.0]), np.array([0.0]))), t_mode


def run_phase(test: bool, source: str = "cloud") -> pd.DataFrame:
    wl = C["wavelength"]
    L = C.get("heater_length", 1000.0)
    rho = C.get("heater_resistivity", 2.0e-7)          # ohm m
    rows, profiles = [], {}
    cases = [dict(clad=5.0, box=C["box_thickness"], hw=HEATER_W, trench=False)] if test else CASES
    for c in cases:
        name = case_name(c)
        if test:
            dt = analytic_temperature(c["clad"], c["hw"])
        elif source == "local":
            if not (OUT / f"{name}_fv.npz").exists():
                print(f"{name}: no local heat result, skipped")
                continue
            dt = load_fv(name)
        elif not (OUT / f"{name}.hdf5").exists():
            print(f"{name}: no heat result, skipped")
            continue
        else:
            dt = load_temperature(name)
        print(f"{name} ...", flush=True)
        dn, t_core, t_mode = heated_dneff(dt)
        dn_per_w_um = dn / P_LIN                          # per (W/um)
        p_pi = wl / (2 * dn_per_w_um)                      # W, independent of heater length
        p_lin_pi = p_pi / L                                # W/um at pi
        z_h = sc.stripe_z()[1][1] + c["clad"] + HEATER_T / 2
        t_heater = float(dt(np.array([0.0]), np.array([z_h]))) * p_lin_pi / P_LIN
        r = rho * (L * 1e-6) / (c["hw"] * 1e-6 * HEATER_T * 1e-6)
        y = np.linspace(0, 150, 301)
        prof = np.asarray(dt(y, np.zeros(1))).ravel()
        profiles[name] = prof / prof[0]
        rows.append(dict(case=name, **c, dn_eff_per_100mW_mm=dn, dT_core_per_100mW_mm=t_core,
                         dT_mode_per_100mW_mm=t_mode, dneff_dT_effective=dn / t_mode,
                         P_pi_mW=p_pi * 1e3, dT_heater_at_pi_K=t_heater, R_ohm=r,
                         V_pi=np.sqrt(p_pi * r), I_pi_mA=np.sqrt(p_pi / r) * 1e3,
                         crosstalk_20um=float(np.interp(20, y, profiles[name])),
                         crosstalk_50um=float(np.interp(50, y, profiles[name])),
                         crosstalk_127um=float(np.interp(127, y, profiles[name]))))
    df = pd.DataFrame(rows)
    tag = "_test" if test else ("_local" if source == "local" else "")
    df.to_csv(OUT / f"heater_phase{tag}.csv", index=False)
    pd.DataFrame(dict(y_um=y, **profiles)).to_csv(OUT / f"crosstalk_profiles{tag}.csv", index=False)
    print(df.drop(columns=["clad", "box", "hw", "trench"]).round(4).to_string(index=False))
    if not test and len(df):
        plot_phase(df, y, profiles, tag)
    return df


def plot_phase(df: pd.DataFrame, y: np.ndarray, profiles: dict, tag: str = "") -> None:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    base = df[(df.hw == HEATER_W) & ~df.trench]
    for b, g in base.groupby("box"):
        ax[0].plot(g.clad, g.P_pi_mW, "o-", label=f"bottom oxide {b:g} µm")
    ax[0].set(xlabel="Top cladding (µm)", ylabel="P$_π$ (mW)", title=f"Power for π (heater {HEATER_W:g} µm wide)")
    ax[0].legend(fontsize=8)
    for name, p in profiles.items():
        if "_hw" + f"{HEATER_W:g}" in name and ("box8" in name):
            ax[1].semilogy(y, np.clip(p, 1e-4, None), label=name.replace(f"_hw{HEATER_W:g}", ""))
    ax[1].axvline(C["dc_port_separation"], color="gray", ls=":", lw=1)
    ax[1].set(xlabel="Lateral distance from heater (µm)", ylabel="ΔT / ΔT(0) at core height",
              title="Thermal crosstalk (bottom oxide 8 µm)")
    ax[1].legend(fontsize=7)
    hw = df[(df.clad == 5.0) & (df.box == 8.0) & ~df.trench].sort_values("hw")
    ax[2].plot(hw.hw, hw.P_pi_mW, "o-", label="P$_π$ (mW)")
    ax2 = ax[2].twinx()
    ax2.plot(hw.hw, hw.V_pi, "s--", color="C1", label="V$_π$ (V)")
    ax[2].set(xlabel="Heater width (µm)", ylabel="P$_π$ (mW)", title="Heater width (cladding 5, oxide 8 µm)")
    ax2.set_ylabel("V$_π$ (V)")
    fig.tight_layout()
    fig.savefig(OUT / f"heater_phase{tag}.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------
# Local cross-check: 2D finite-volume heat solver (free)
# ----------------------------------------------------------------------------------
def _axis(points: list[float], lo: float, hi: float, fine: float, coarse: float, fine_zone: tuple) -> np.ndarray:
    """Cell boundaries from lo to hi: `fine` spacing inside fine_zone, `coarse` outside,
    with every key point in `points` on a boundary."""
    a, b = fine_zone
    segs = [np.arange(lo, a, coarse), np.arange(a, b, fine), np.arange(b, hi, coarse), [hi]]
    x = np.unique(np.round(np.concatenate(segs + [np.asarray(points, float)]), 6))
    return x[(x >= lo) & (x <= hi)]


def fv_temperature(clad: float, box: float, hw: float, trench: bool):
    """Same model as heat_sim (heater power P_LIN, Si bottom at T0, other faces adiabatic),
    solved by finite volumes on a rectilinear grid. Returns dt(y, z) and the grid map."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.interpolate import RegularGridInterpolator

    z_clad_top = sc.stripe_z()[1][1] + clad
    z_si = sc.core_bottom() - box
    z_min, z_max = z_si - SI_T, z_clad_top + HEATER_T + 1.0
    o, w = TRENCH["offset"], TRENCH["width"]
    ykeys = [-hw / 2, hw / 2] + ([-o - w, -o, o, o + w] if trench else [])
    yb = _axis(ykeys, -Y_HALF, Y_HALF, 0.1, 2.0, (-40.0, 40.0))
    zkeys = [z_si, z_clad_top, z_clad_top + HEATER_T] + list(np.linspace(z_clad_top, z_clad_top + HEATER_T, 4))
    zb = _axis(zkeys, z_min, z_max, 0.1, 2.0, (z_si - 4.0, z_max))
    yc, zc = (yb[1:] + yb[:-1]) / 2, (zb[1:] + zb[:-1]) / 2
    dy, dz = np.diff(yb), np.diff(zb)
    Y, Z = np.meshgrid(yc, zc, indexing="ij")
    k = np.full(Y.shape, K_SIO2)
    k[Z < z_si] = K_SI
    k[Z > z_clad_top] = K_AIR
    heater = (np.abs(Y) < hw / 2) & (Z > z_clad_top) & (Z < z_clad_top + HEATER_T)
    k[heater] = K_PT
    if trench:
        k[(np.abs(Y) > o) & (np.abs(Y) < o + w) & (Z > z_si) & (Z < z_clad_top)] = K_AIR
    q = np.zeros(Y.shape)
    q[heater] = P_LIN / (hw * HEATER_T)
    q *= dy[:, None] * dz[None, :] * P_LIN / np.sum(q * dy[:, None] * dz[None, :])  # exact total power

    ny, nz = Y.shape
    idx = np.arange(ny * nz).reshape(ny, nz)
    rows, cols, vals = [], [], []
    diag = np.zeros(ny * nz)
    # y-faces
    g = dz[None, :] / (dy[:-1, None] / 2 / k[:-1] + dy[1:, None] / 2 / k[1:])
    for a, b_ in ((idx[:-1], idx[1:]),):
        rows += [a.ravel(), b_.ravel()]
        cols += [b_.ravel(), a.ravel()]
        vals += [-g.ravel(), -g.ravel()]
        np.add.at(diag, a.ravel(), g.ravel())
        np.add.at(diag, b_.ravel(), g.ravel())
    # z-faces
    g = dy[:, None] / (dz[None, :-1] / 2 / k[:, :-1] + dz[None, 1:] / 2 / k[:, 1:])
    a, b_ = idx[:, :-1], idx[:, 1:]
    rows += [a.ravel(), b_.ravel()]
    cols += [b_.ravel(), a.ravel()]
    vals += [-g.ravel(), -g.ravel()]
    np.add.at(diag, a.ravel(), g.ravel())
    np.add.at(diag, b_.ravel(), g.ravel())
    # bottom face held at T0 (dt = 0)
    np.add.at(diag, idx[:, 0], dy * k[:, 0] / (dz[0] / 2))
    A = sp.csr_matrix((np.concatenate(vals + [diag]),
                       (np.concatenate(rows + [np.arange(ny * nz)]), np.concatenate(cols + [np.arange(ny * nz)]))),
                      shape=(ny * nz, ny * nz))
    t = spla.spsolve(A.tocsc(), q.ravel()).reshape(ny, nz)
    interp = RegularGridInterpolator((yc, zc), t, bounds_error=False, fill_value=None)

    def dt(y, z):
        yy, zz = np.meshgrid(np.atleast_1d(y), np.atleast_1d(z), indexing="ij")
        return np.squeeze(interp(np.stack([yy.ravel(), zz.ravel()], axis=1)).reshape(yy.shape))

    return dt, (yc, zc, t)


def run_thermal_local() -> None:
    for c in CASES:
        name = case_name(c)
        _, (yc, zc, t) = fv_temperature(**c)
        np.savez_compressed(OUT / f"{name}_fv.npz", y=yc, z=zc, dt=t)
        print(f"{name}: dT max {t.max():.1f} K at P' = {P_LIN * 1e6:.0f} mW/mm", flush=True)


def load_fv(name: str):
    from scipy.interpolate import RegularGridInterpolator

    f = np.load(OUT / f"{name}_fv.npz")
    interp = RegularGridInterpolator((f["y"], f["z"]), f["dt"], bounds_error=False, fill_value=None)

    def dt(y, z):
        yy, zz = np.meshgrid(np.atleast_1d(y), np.atleast_1d(z), indexing="ij")
        return np.squeeze(interp(np.stack([yy.ravel(), zz.ravel()], axis=1)).reshape(yy.shape))

    return dt


# ----------------------------------------------------------------------------------
# Metal absorption (local)
# ----------------------------------------------------------------------------------
METAL_CLADS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]


def run_metal() -> pd.DataFrame:
    pt = td.material_library["Pt"]["Werner2009"]
    csv = OUT / "metal_loss.csv"
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    z_top = sc.stripe_z()[1][1]
    for clad in METAL_CLADS:
        if any(np.isclose(r["top_cladding_um"], clad) for r in rows):
            continue
        box = td.Box.from_bounds((-td.inf, -HEATER_W / 2, z_top + clad), (td.inf, HEATER_W / 2, z_top + clad + HEATER_T))
        heater = td.Structure(geometry=box, medium=pt)
        # The metal would otherwise force ~15 nm cells across its whole width; only its
        # lower surface matters, so cells are 100 nm along the width and 15 nm in z.
        grid = td.GridSpec.auto(min_steps_per_wvl=12, wavelength=C["wavelength"], override_structures=[
            sc.mesh_override(C["wg_width"] + 3.0),
            td.MeshOverrideStructure(geometry=box, dl=(None, 0.1, 0.015)),
        ])
        center_z = (clad + HEATER_T) / 2
        ms = sc.mode_solver(sc.waveguide() + [heater], num_modes=2, span_y=10.0, span_z=clad + 6.0,
                            center_z=center_z, target_neff=C["wg_neff"], with_substrate=False, grid_spec=grid)
        d = ms.solve()
        m = sc.te0_index(d, 0)
        n = complex(d.n_complex.isel(mode_index=m, f=0).values)
        rows.append(dict(top_cladding_um=clad, n_eff=n.real, metal_loss_db_per_cm=sc.loss_db_per_cm(n)))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(csv, index=False)      # checkpoint
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metal_loss.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.semilogy(df.top_cladding_um, df.metal_loss_db_per_cm.clip(lower=1e-6), "o-")
    ax.axhline(0.01, color="gray", ls=":", lw=1, label="0.01 dB/cm")
    ax.set(xlabel="Top cladding (µm)", ylabel="Absorption under the heater (dB/cm)",
           title=f"Pt heater {HEATER_W:g} µm wide over the waveguide")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "metal_loss.png", dpi=150)
    plt.close(fig)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["thermal", "thermal-local", "phase", "metal"])
    ap.add_argument("--source", choices=["cloud", "local"], default="cloud",
                    help="phase: temperature maps from Tidy3D (cloud) or the local finite-volume solver")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--test", action="store_true", help="phase: run the pipeline on an analytic temperature map")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.step == "thermal":
        run_thermal(args.estimate)
    elif args.step == "thermal-local":
        run_thermal_local()
    elif args.step == "phase":
        run_phase(args.test, args.source)
    else:
        run_metal()
