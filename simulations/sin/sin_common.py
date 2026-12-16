"""
Shared definitions for the SiN double-stripe simulations (Tidy3D).

Stack (all values from pdk/sin/constants.csv, the single source of truth):

    Si substrate
    SiO2 bottom oxide          BOX_T
    SiN lower stripe           SIN_T
    SiO2 between the stripes   SIN_GAP
    SiN upper stripe           SIN_T
    SiO2 top cladding          CLAD_T  (heater height)

Coordinates (Tidy3D units: um):
    x = propagation, y = lateral (width), z = vertical.
    z = 0 is the middle of the oxide between the two stripes, so the core is symmetric about z = 0.

Run the scripts in this folder from the repository root, e.g.
    uv run --group sim python -m simulations.sin.<script>

Mode solving (FDE) runs locally and costs no FlexCredits. Only FDTD / EME jobs submitted
with td.web.run() use credits.
"""

from __future__ import annotations

import numpy as np
import tidy3d as td
from tidy3d.plugins.mode import ModeSolver

from pdk.sin.constants import CONSTANTS

# ----------------------------------------------------------------------------------
# Stack and design values (um)
# ----------------------------------------------------------------------------------
WAVELENGTH = CONSTANTS["wavelength"]          # 0.928
WG_WIDTH = CONSTANTS["wg_width"]              # stripe width (baseline 1.0)
SIN_T = CONSTANTS["sin_thickness"]            # each stripe (baseline 0.065)
SIN_GAP = CONSTANTS["sin_gap"]                # oxide between stripes (baseline 0.25)
BOX_T = CONSTANTS["box_thickness"]            # bottom oxide (placeholder 8)
CLAD_T = CONSTANTS["top_cladding_thickness"]  # top cladding (placeholder 8)

# Thermo-optic coefficients (1/K), approximate literature values near 1 um.
# Used later for the heater simulations (task 17).
DNDT_SIN = 2.45e-5
DNDT_SIO2 = 0.95e-5

# ----------------------------------------------------------------------------------
# Materials (Tidy3D material library, dispersive)
# ----------------------------------------------------------------------------------
SIN = td.material_library["Si3N4"]["Luke2015PMLStable"]   # stoichiometric LPCVD SiN
SIO2 = td.material_library["SiO2"]["Palik_NoLoss"]       # lossless; the Horiba fit has k ~ 4e-4 at 928 nm, unphysical for silica
SI = td.material_library["cSi"]["Green2008"]                # absorbing at 928 nm


def freq(wavelength: float = WAVELENGTH) -> float:
    """Frequency (Hz) of a vacuum wavelength in um."""
    return td.C_0 / wavelength


def index(medium: td.Medium, wavelength: float = WAVELENGTH) -> float:
    """Real refractive index of a (dispersive) medium at a wavelength in um."""
    n, _k = medium.nk_model(freq(wavelength))
    return float(np.squeeze(n))


def heated(medium: td.AbstractMedium, dndt: float, delta_t: float, wavelength: float = WAVELENGTH) -> td.Medium:
    """Non-dispersive copy of a medium at one wavelength, with its index raised by dndt * delta_t."""
    return td.Medium(permittivity=(index(medium, wavelength) + dndt * delta_t) ** 2)


# ----------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------
def stripe_z(sin_t: float = SIN_T, sin_gap: float = SIN_GAP) -> list[tuple[float, float]]:
    """[(z_min, z_max)] of the lower and upper stripes."""
    return [(-sin_gap / 2 - sin_t, -sin_gap / 2), (sin_gap / 2, sin_gap / 2 + sin_t)]


def core_bottom(sin_t: float = SIN_T, sin_gap: float = SIN_GAP) -> float:
    """z of the bottom of the lower stripe (= top of the bottom oxide)."""
    return -sin_gap / 2 - sin_t


def waveguide(
    width: float = WG_WIDTH,
    y0: float = 0.0,
    sin_t: float = SIN_T,
    sin_gap: float = SIN_GAP,
    length: float = td.inf,
    x0: float = 0.0,
    medium: td.AbstractMedium = SIN,
) -> list[td.Structure]:
    """The two SiN stripes of one straight waveguide, centred at (x0, y0), along x."""
    return [
        td.Structure(
            geometry=td.Box.from_bounds(
                rmin=(x0 - length / 2, y0 - width / 2, z0),
                rmax=(x0 + length / 2, y0 + width / 2, z1),
            ),
            medium=medium,
        )
        for z0, z1 in stripe_z(sin_t, sin_gap)
    ]


def coupled_pair(
    gap: float,
    width: float = WG_WIDTH,
    sin_t: float = SIN_T,
    sin_gap: float = SIN_GAP,
) -> list[td.Structure]:
    """Two parallel waveguides with edge-to-edge gap `gap` (directional-coupler cross-section)."""
    pitch = width + gap
    return waveguide(width, +pitch / 2, sin_t, sin_gap) + waveguide(width, -pitch / 2, sin_t, sin_gap)


def substrate(
    box_t: float = BOX_T, sin_t: float = SIN_T, sin_gap: float = SIN_GAP
) -> td.Structure:
    """Si substrate below the bottom oxide (the background medium is SiO2)."""
    z_top = core_bottom(sin_t, sin_gap) - box_t
    return td.Structure(
        geometry=td.Box.from_bounds(rmin=(-td.inf, -td.inf, z_top - 1000.0), rmax=(td.inf, td.inf, z_top)),
        medium=SI,
    )


def mesh_override(
    width_span: float, sin_t: float = SIN_T, sin_gap: float = SIN_GAP, dz: float = 0.005, dy: float = 0.02
) -> td.MeshOverrideStructure:
    """Fine, uniform mesh over the core.

    The stripes are only ~65 nm thick and the local solver has no subpixel averaging, so the
    grid lines must fall exactly on the SiN/SiO2 interfaces, or the stripes come out thicker
    or thinner than drawn (a few nm changes n_eff in the 3rd decimal). The override box spans
    exactly from the bottom of the lower stripe to the top of the upper stripe, and dz (5 nm)
    divides both the stripe thickness and the gap, so every interface sits on a grid line.
    Same idea laterally: width_span / 2 - width / 2 should be a multiple of dy.
    """
    z_lo, z_hi = stripe_z(sin_t, sin_gap)[0][0], stripe_z(sin_t, sin_gap)[1][1]
    return td.MeshOverrideStructure(
        geometry=td.Box.from_bounds(rmin=(-td.inf, -width_span / 2, z_lo), rmax=(td.inf, width_span / 2, z_hi)),
        dl=(None, dy, dz),
    )


# ----------------------------------------------------------------------------------
# Mode solver (local, no credits)
# ----------------------------------------------------------------------------------
def mode_solver(
    structures: list[td.Structure],
    wavelength: float | np.ndarray = WAVELENGTH,
    num_modes: int = 4,
    span_y: float = 12.0,
    span_z: float = 10.0,
    box_t: float = BOX_T,
    with_substrate: bool = True,
    core_width: float = WG_WIDTH,
    mesh_span_y: float | None = None,
    center_z: float = 0.0,
    target_neff: float | None = None,
    clad_medium: td.AbstractMedium = SIO2,
    grid_spec: td.GridSpec | None = None,
    bend_radius: float | None = None,
    min_steps_per_wvl: int = 15,
    num_pml: tuple[int, int] = (12, 12),
    sin_t: float = SIN_T,
    sin_gap: float = SIN_GAP,
) -> ModeSolver:
    """ModeSolver on the y-z cross-section at x = 0.

    The window is span_y x span_z, centred at (y, z) = (0, center_z). The default
    12 x 10 um centred on the core gives the same n_eff (to ~1e-4) as 14 x 12 um and
    refined meshes, in ~20-60 s and ~3 GB of RAM. Without subpixel averaging, a few mesh
    settings give an n_eff off by ~0.004; check final numbers with a mesh change or with
    the remote (subpixel) mode solver.

    Fine mesh: spans core_width + 3 um laterally (or mesh_span_y if given), so that the
    stripe edges at +-core_width/2 fall on grid lines (the 1.5 um margin is a multiple of
    the 20 nm lateral cell). core_width is the total width of what is simulated: one
    stripe width, or 2 * width + gap for a coupled pair.

    Substrate: with with_substrate=True the Si substrate starts box_t below the core. It
    is inside the window only if the window reaches that far down (move the window with
    center_z for the leakage study); the PML layers then let the solver report substrate
    leakage as an imaginary part of n_eff.

    Bends: bend_radius (um, in the y-x plane, curvature centre at y = -bend_radius) gives
    the mode of a bent waveguide; radiation leaks towards +y into the PML, and n_eff is
    referred to the radius at the plane centre. With the substrate in the window, pass a
    target_neff near the expected guided mode (e.g. 1.52): by default the solver searches
    near the SiN index and then returns lossy modes that live in the silicon.
    """
    wls = np.atleast_1d(wavelength)
    freqs = list(td.C_0 / wls)
    structs = list(structures)
    # Add the substrate only if it reaches into the window (otherwise Tidy3D warns that
    # the structure is outside the simulation domain, once per simulation).
    if with_substrate and core_bottom(sin_t, sin_gap) - box_t > center_z - span_z / 2:
        structs.append(substrate(box_t, sin_t, sin_gap))

    sim = td.Simulation(
        size=(1.0, span_y, span_z),
        center=(0, 0, center_z),
        medium=clad_medium,
        structures=structs,
        grid_spec=grid_spec or td.GridSpec.auto(
            min_steps_per_wvl=min_steps_per_wvl,
            wavelength=float(wls.min()),
            override_structures=[mesh_override(mesh_span_y or core_width + 3.0, sin_t, sin_gap)],
        ),
        run_time=1e-12,
        boundary_spec=td.BoundarySpec.all_sides(td.Periodic()),
    )
    plane = td.Box(center=(0, 0, center_z), size=(0, span_y, span_z))
    target = target_neff if target_neff is not None else index(SIN, float(wls.min()))
    bend = dict(bend_radius=bend_radius, bend_axis=1) if bend_radius is not None else {}
    spec = td.ModeSpec(num_modes=num_modes, target_neff=target, num_pml=num_pml, **bend)
    return ModeSolver(simulation=sim, plane=plane, mode_spec=spec, freqs=freqs)


def frozen_grid(ms: ModeSolver) -> td.GridSpec:
    """The exact grid of an existing solver, to reuse when only material indices change.

    The automatic grid depends on the material indices, and without subpixel averaging a
    small grid change shifts n_eff by more than a small index change does. Reusing one grid
    makes differences between such solves (e.g. temperature steps) smooth.
    """
    b = ms.simulation.grid.boundaries
    return td.GridSpec(
        grid_x=td.CustomGridBoundaries(coords=list(b.x)),
        grid_y=td.CustomGridBoundaries(coords=list(b.y)),
        grid_z=td.CustomGridBoundaries(coords=list(b.z)),
    )


def solve(ms: ModeSolver, remote: bool = False, task_name: str = "sin_mode", path: str = "mode_data.hdf5"):
    """Solve locally (no credits) or on the Tidy3D cloud (subpixel averaging; uses FlexCredits).

    Returns ModeSolverData either way.
    """
    if not remote:
        return ms.solve()
    from tidy3d import web

    sim = td.ModeSimulation.from_simulation(ms.simulation, plane=ms.plane, mode_spec=ms.mode_spec, freqs=ms.freqs)
    return web.run(sim, task_name=task_name, path=path).modes


def te0_index(data, freq_index: int) -> int:
    """Index of the TE0 mode: the highest-n_eff mode with TE fraction > 0.5."""
    n = np.asarray(data.n_complex.isel(f=freq_index).values).real
    te = np.asarray(data.pol_fraction.te.isel(f=freq_index).values)
    cand = [m for m in range(len(n)) if te[m] > 0.5]
    if not cand:
        raise RuntimeError("no TE-like mode found")
    return max(cand, key=lambda m: n[m])


def te_fraction(data, mode_index: int = 0, freq_index: int = 0) -> float:
    """Fraction of |E|^2 in the lateral (Ey) component: ~1 for TE-like, ~0 for TM-like."""
    return float(np.squeeze(data.pol_fraction.te.isel(mode_index=mode_index, f=freq_index)))


def loss_db_per_cm(n_eff_complex: complex, wavelength: float = WAVELENGTH) -> float:
    """Propagation loss (dB/cm) from the imaginary part of n_eff (e.g. substrate leakage)."""
    alpha = 4 * np.pi * np.imag(n_eff_complex) / (wavelength * 1e-4)  # 1/cm
    return float(10 * np.log10(np.e) * alpha)


if __name__ == "__main__":
    # Quick self-check of the baseline stack at 928 nm.
    print(f"n(SiN) = {index(SIN):.4f}, n(SiO2) = {index(SIO2):.4f}, n(Si) = {index(SI):.3f} at {WAVELENGTH * 1e3:.0f} nm")
    ms = mode_solver(waveguide(), num_modes=2)
    data = ms.solve()
    for m in range(2):
        n = complex(np.squeeze(data.n_complex.isel(mode_index=m)))
        print(f"mode {m}: n_eff = {n.real:.5f}, TE fraction = {te_fraction(data, m):.2f}, "
              f"leakage = {loss_db_per_cm(n):.2e} dB/cm")
