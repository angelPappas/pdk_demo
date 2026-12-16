"""Builds the Tidy3D simulation of the coupler cell. Port planes = x = +-x_end (end of the leads).
Ports (model numbering): 1 lower-left, 2 upper-left, 3 lower-right, 4 upper-right."""
import numpy as np
import tidy3d as td
import config as cfg
from t3d_common import dc_structures, FILM_T, WG_BASE, SIO2

PORT_Y_SPAN, PORT_Z = 3.8, (-1.1, FILM_T + 1.1)


def mode_spec():
    return td.ModeSpec(num_modes=2, target_neff=1.95,
                       sort_spec=td.ModeSortSpec(filter_key="TE_fraction", filter_reference=0.5,
                                                 filter_order="over", sort_key="n_eff",
                                                 sort_order="descending"))


def x_end(length):
    return length / 2 + cfg.S_LEN + cfg.LEAD


def build(gap, length, launch=1):
    structs, xe = dc_structures(gap, length, cfg.PORT_SEP, cfg.S_LEN, cfg.LEAD)
    f_lo, f_hi = td.C_0 / cfg.WL_MAX, td.C_0 / cfg.WL_MIN
    freqs = list(np.linspace(f_lo, f_hi, cfg.N_FREQ))
    fc, bw = (f_lo + f_hi) / 2, f_hi - f_lo
    yp = {1: -cfg.PORT_SEP / 2, 2: cfg.PORT_SEP / 2, 3: -cfg.PORT_SEP / 2, 4: cfg.PORT_SEP / 2}
    xs = {1: -xe, 2: -xe, 3: xe, 4: xe}
    zc, zs = sum(PORT_Z) / 2, PORT_Z[1] - PORT_Z[0]
    ms = mode_spec()
    mons = [td.ModeMonitor(center=(xs[k], yp[k], zc), size=(0, PORT_Y_SPAN, zs), freqs=freqs,
                           mode_spec=ms, name=f"p{k}") for k in (1, 2, 3, 4)]
    # reflection monitors sit 0.8 um BEHIND the source: a monitor on the source plane picks up injection artifacts
    mons += [td.ModeMonitor(center=(-xe - 0.8, yp[k], zc), size=(0, PORT_Y_SPAN, zs), freqs=freqs,
                            mode_spec=ms, name=f"r{k}") for k in (1, 2)]
    src = td.ModeSource(center=(xs[launch], yp[launch], zc), size=(0, PORT_Y_SPAN, zs),
                        source_time=td.GaussianPulse(freq0=fc, fwidth=bw / 2.2),
                        direction="+", mode_spec=ms, mode_index=0, name="src")
    x_dom, y_dom = xe + 1.5, cfg.PORT_SEP / 2 + WG_BASE / 2 + 2.2
    z0, z1 = -1.2, FILM_T + 1.2
    mesh = td.MeshOverrideStructure(
        geometry=td.Box.from_bounds((-x_dom, -y_dom, -0.3), (x_dom, y_dom, FILM_T + 0.3)),
        dl=(None, cfg.MESH_DY, cfg.MESH_DZ))
    return td.Simulation(
        size=(2 * x_dom, 2 * y_dom, z1 - z0), center=(0, 0, (z0 + z1) / 2),
        structures=structs, sources=[src], monitors=mons, medium=SIO2,
        grid_spec=td.GridSpec.auto(wavelength=1.55, min_steps_per_wvl=cfg.MIN_STEPS_PER_WL,
                                   override_structures=[mesh]),
        run_time=cfg.RUN_TIME, boundary_spec=td.BoundarySpec.all_sides(td.PML()), shutoff=1e-6)
