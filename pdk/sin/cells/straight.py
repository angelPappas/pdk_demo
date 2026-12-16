"""Straight double-stripe waveguide."""

import gdsfactory as gf

from ..constants import CONSTANTS
from ..cross_sections import wg


@gf.cell
def straight(
    length: float = 100.0,
    width: float = CONSTANTS["wg_width"],
) -> gf.Component:
    """Straight waveguide of `length` (um) along x. Ports o1 (left), o2 (right)."""
    c = gf.components.straight(length=length, cross_section=wg(width=width))
    c.info["length"] = length
    return c
