"""Tape-out file: the folded 12-mode mesh chip (22 x 16 mm) and the test die (10 x 10 mm) side by
side, 500 um apart (dicing lane). Each die keeps its own facets and pads.

Run from the repository root:
    python -m pdk.sin.layouts.tapeout      -> gds/sin_tapeout.gds
"""

import gdsfactory as gf

from .mesh12_chip import OUT
from .mesh12_folded import mesh12_folded
from .test_die import DIE_W, sin_test_die

LANE = 500.0


@gf.cell
def sin_tapeout() -> gf.Component:
    c = gf.Component()
    chip = mesh12_folded()
    c << chip
    die = c << sin_test_die()
    die.dmove((chip.dxmax + LANE, chip.dymin - (-DIE_W / 2)))
    return c


if __name__ == "__main__":
    path = sin_tapeout().write_gds(OUT / "sin_tapeout.gds")
    print("wrote", path)
