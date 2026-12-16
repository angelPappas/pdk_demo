"""2x2 directional coupler: two double-stripe guides brought together by S-bends."""

import gdsfactory as gf
import numpy as np

from ..constants import CONSTANTS
from ..cross_sections import wg


def arm_centerline(sign: int, gap: float, length: float, port_separation: float, s_bend_length: float,
                   width: float, npoints: int = 401) -> np.ndarray:
    """Centreline (x, y) of one arm, sign = +1 (top) or -1 (bottom), x from 0 to 2 s + L.

    Each S-bend has the bend_s profile y(t) = dy (t - sin(2 pi t) / (2 pi)): zero slope and
    zero curvature where it meets the straight coupled section and the port leads.
    """
    y_port, y_cpl = port_separation / 2, (width + gap) / 2
    t = np.linspace(0, 1, npoints)
    prof = t - np.sin(2 * np.pi * t) / (2 * np.pi)                 # 0 -> 1
    s = s_bend_length
    x_in, y_in = s * t, y_port + (y_cpl - y_port) * prof          # port -> coupler
    x_out, y_out = s + length + s * t, y_cpl + (y_port - y_cpl) * prof
    # the straight section is the segment between the last point of the first S-bend and the
    # first point of the second; drop the duplicate point when length == 0
    x = np.concatenate([x_in, x_out if length > 0 else x_out[1:]])
    y = np.concatenate([y_in, y_out if length > 0 else y_out[1:]])
    return np.column_stack([x, sign * y])


@gf.cell
def directional_coupler(
    gap: float = CONSTANTS["dc_gap"],
    length: float = CONSTANTS["dc_length"],
    port_separation: float = CONSTANTS["dc_port_separation"],
    s_bend_length: float = CONSTANTS["dc_s_bend_length"],
    width: float = CONSTANTS["wg_width"],
) -> gf.Component:
    """Symmetric 2x2 directional coupler (defaults: 50:50 at 928 nm, task 10).

    Args:
        gap: edge-to-edge gap in the straight coupled section (um).
        length: straight coupled length, without the S-bends (um).
        port_separation: centre-to-centre distance of the arms at the ports (um).
        s_bend_length: length of each S-bend along x (um).
        width: waveguide width (um).

    Ports (gdsfactory convention): o1 bottom-left, o2 top-left, o3 top-right, o4 bottom-right.
    Bar: o1 -> o4, o2 -> o3. Cross: o1 -> o3, o2 -> o4.
    """
    dy = (port_separation - (width + gap)) / 2
    if dy <= 0:
        raise ValueError(f"port_separation ({port_separation}) must exceed width + gap ({width + gap})")
    r_min = s_bend_length**2 / (2 * np.pi * dy)
    if r_min < CONSTANTS["wg_radius_min"] - 1e-6:
        raise ValueError(f"S-bend radius {r_min:.1f} um < wg_radius_min ({CONSTANTS['wg_radius_min']} um)")
    xs = wg(width=width)
    c = gf.Component()
    for sign in (+1, -1):
        c << gf.Path(arm_centerline(sign, gap, length, port_separation, s_bend_length, width)).extrude(xs)
    x_end = 2 * s_bend_length + length
    y = port_separation / 2
    c.add_port("o1", center=(0, -y), width=width, orientation=180, cross_section=xs)
    c.add_port("o2", center=(0, y), width=width, orientation=180, cross_section=xs)
    c.add_port("o3", center=(x_end, y), width=width, orientation=0, cross_section=xs)
    c.add_port("o4", center=(x_end, -y), width=width, orientation=0, cross_section=xs)
    for k, v in dict(gap=gap, length=length, port_separation=port_separation, s_bend_length=s_bend_length,
                     width=width, s_bend_min_radius=float(r_min), total_length=float(x_end)).items():
        c.info[k] = v
    return c
