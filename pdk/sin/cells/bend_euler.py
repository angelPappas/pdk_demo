"""Euler bends (90 and 180 degrees) of the double-stripe waveguide.

Euler bends ramp the curvature linearly from zero, so there is no mode mismatch where
they meet a straight guide (task 8: a circular bend of the same size loses ~45x more,
almost all of it at its two straight-to-bend junctions). gdsfactory's `radius` is the
footprint: the tightest local radius is ~0.71 R for 90 deg and ~0.91 R for 180 deg
(p = 0.5), and it must stay >= wg_radius_min.
"""

import gdsfactory as gf

from ..constants import CONSTANTS
from ..cross_sections import wg

P_EULER = 0.5   # fraction of the bend with varying curvature (as simulated in task 8)


def _check(c: gf.Component) -> gf.Component:
    r_min = float(c.info["min_bend_radius"])
    if r_min < CONSTANTS["wg_radius_min"] - 1e-6:
        raise ValueError(
            f"local bend radius {r_min:.1f} um < wg_radius_min {CONSTANTS['wg_radius_min']} um; "
            "increase the radius"
        )
    return c


@gf.cell
def bend_euler(
    radius: float = CONSTANTS["wg_radius"],
    width: float = CONSTANTS["wg_width"],
) -> gf.Component:
    """90 deg Euler bend, footprint `radius` x `radius` (um). o1 heading +x at (0, 0),
    o2 heading +y at (radius, radius). Default 110 um: ~0.0007 dB (task 8).
    Bends larger than 150 um are drawn with npoints = 400, so one polygon stays well under the
    GDS limit of ~4000 vertices (segments < 2 um, deviation from the curve < 1 nm)."""
    npoints = 400 if radius > 150 else None
    c = gf.components.bend_euler(radius=radius, angle=90, p=P_EULER, npoints=npoints,
                                 cross_section=wg(width=width, radius=radius))
    return _check(c)


@gf.cell
def bend_euler_180(
    radius: float = CONSTANTS["wg_radius"],
    width: float = CONSTANTS["wg_width"],
) -> gf.Component:
    """180 deg Euler bend (U-turn). o1 at (0, 0) and o2 at (0, 2 x radius), both facing -x,
    so light enters heading +x and leaves heading -x. Used for loop-backs and, in concentric
    sets, for the fold of the mesh. Default 110 um: tightest radius ~100 um.
    Drawn with npoints = 600 so the polygon stays under the GDS limit of ~4000 vertices."""
    c = gf.components.bend_euler(radius=radius, angle=180, p=P_EULER, npoints=600,
                                 cross_section=wg(width=width, radius=radius))
    return _check(c)