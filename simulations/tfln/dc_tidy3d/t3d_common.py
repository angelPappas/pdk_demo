"""Tidy3D geometry for the TFLN WG1 directional coupler (same stack as tfln_common.py).
Axes: x = propagation, y = lateral, z = vertical (z = 0 is the BOX top / slab bottom).
All lengths in um (tidy3d units); tfln_common.py is in metres, so constants are converted."""
import numpy as np
import tidy3d as td
import tfln_common as C
from tfln_common import arm_centerline, offset_polygon

FILM_T, RIDGE_H, SLAB_T = C.FILM_T * 1e6, C.RIDGE_H * 1e6, C.SLAB_T * 1e6
BOX_T, CLAD_T, WG_BASE = C.BOX_T * 1e6, C.CLAD_T * 1e6, C.WG_BASE * 1e6
SIDEWALL = np.radians(90.0 - C.ANGLE_DEG)      # from vertical (wall is 70 deg from the slab)
SIO2 = td.Medium(permittivity=1.444 ** 2)


def ln_medium(wl_um=1.55):
    """x-cut LN, light along crystal Y, lateral crystal Z, vertical crystal X: diag(no,ne,no).
    Non-dispersive (index fixed at wl_um), as in the Lumerical scripts."""
    no, ne = C.sellmeier(wl_um)
    return td.AnisotropicMedium(xx=td.Medium(permittivity=no ** 2),
                                yy=td.Medium(permittivity=ne ** 2),
                                zz=td.Medium(permittivity=no ** 2))


def ridge(vertices_xy, ln):
    """Ridge with sloped walls; the polygon is the BASE outline (z = SLAB_T)."""
    return td.Structure(
        geometry=td.PolySlab(vertices=vertices_xy, axis=2, slab_bounds=(SLAB_T, FILM_T),
                             sidewall_angle=SIDEWALL, reference_plane="bottom"),
        medium=ln)


def dc_structures(gap, length, port_sep, s_len, lead, wl_um=1.55, n_pts=500, y_half=6.0):
    """Two arms: coupled straight of `length`, sine S-bends of x-length `s_len`, straight leads.
    gap = edge-to-edge BASE gap in the coupled section; port_sep = centre-to-centre at the ports."""
    ln = ln_medium(wl_um)
    d_c = WG_BASE + gap
    x_end = length / 2 + s_len + lead
    xb = x_end + 4.0
    structs = [
        td.Structure(geometry=td.Box.from_bounds((-xb, -y_half - 3, -BOX_T - 2),
                                                 (xb, y_half + 3, FILM_T + CLAD_T)), medium=SIO2),
        td.Structure(geometry=td.Box.from_bounds((-xb, -y_half - 3, 0), (xb, y_half + 3, SLAB_T)),
                     medium=ln),
    ]
    # sparse vertices: dense vertices make the sloped-wall extrusion self-intersect
    def half(x0, x1, n):
        return np.linspace(x0, x1, n)
    n_s = max(int(s_len / 0.6), 8)
    x_l = np.concatenate([[-x_end - 2.0, -x_end], half(-length / 2 - s_len, -length / 2, n_s)[:-1]])
    x = np.concatenate([x_l, [-length / 2, length / 2], -x_l[::-1]])
    x = np.unique(np.round(x, 6))
    for sign in (1, -1):
        y = arm_centerline(sign, x, length, d_c, port_sep, s_len)
        structs.append(ridge(offset_polygon(x, y, WG_BASE), ln))
    return structs, x_end


def min_bend_radius(length, gap, port_sep, s_len):
    """Smallest radius of curvature of the sine S-bend (um)."""
    d_c = WG_BASE + gap
    x = np.linspace(length / 2, length / 2 + s_len, 4001)
    y = arm_centerline(1, x, length, d_c, port_sep, s_len)
    dy, ddy = np.gradient(y, x), np.gradient(np.gradient(y, x), x)
    k = np.abs(ddy) / (1 + dy ** 2) ** 1.5
    return 1.0 / k.max()
