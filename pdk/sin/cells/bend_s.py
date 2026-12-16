"""S-bend with a smooth (sine-integral) lateral profile."""

import gdsfactory as gf
import numpy as np

from ..constants import CONSTANTS
from ..cross_sections import wg


@gf.cell
def bend_s(
    dy: float = 20.0,
    length: float = 200.0,
    width: float = CONSTANTS["wg_width"],
    npoints: int = 401,
) -> gf.Component:
    """S-bend that shifts the waveguide laterally by `dy` over `length` (um).

    The lateral profile is y(t) = dy * (t - sin(2*pi*t) / (2*pi)), t = x / length: zero
    slope and zero curvature at both ends, so like an Euler bend it joins a straight guide
    without a mode mismatch. Its tightest radius is length^2 / (2*pi*|dy|), which must stay
    >= wg_radius_min (75 um): e.g. dy = 20 um needs length >= 97 um.

    Same profile as the TFLN PDK's bend_s.
    """
    r_min = float(length**2 / (2 * np.pi * abs(dy))) if dy else float("inf")
    if r_min < CONSTANTS["wg_radius_min"] - 1e-6:
        need = float(np.sqrt(2 * np.pi * abs(dy) * CONSTANTS["wg_radius_min"]))
        raise ValueError(f"S-bend radius {r_min:.1f} um < wg_radius_min; use length >= {need:.1f} um for dy = {dy} um")
    t = np.linspace(0.0, 1.0, npoints)
    x = length * t
    y = dy * (t - np.sin(2 * np.pi * t) / (2 * np.pi))
    path = gf.Path(np.column_stack([x, y]))
    xs = wg(width=width)

    c = gf.Component()
    c << path.extrude(xs)
    # The ideal profile is exactly horizontal at both ends; set the ports there so instances
    # stay on grid (finite-difference end tangents are ~1e-4 deg off axis).
    c.add_port(name="o1", center=(0, 0), width=width, orientation=180, cross_section=xs)
    c.add_port(name="o2", center=(length, dy), width=width, orientation=0, cross_section=xs)
    c.info["dy"] = dy
    c.info["length"] = length
    c.info["path_length"] = float(path.length())
    c.info["min_radius"] = r_min
    return c
