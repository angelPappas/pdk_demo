"""Edge coupler: linear lateral taper of the double stripe down to a narrow tip at the facet.

Design (task 14, simulations/sin/edge_coupler.py): both stripes taper together (as in the
reference chip) from the waveguide width to ec_tip_width over ec_taper_length.
    tip 0.22 um: 0.40 dB overlap with a 5.6 um MFD fiber mode
    linear taper 600 um: 0.29 dB at 928 nm (EME)  -> ~0.7 dB per facet
A short straight of tip width continues past the facet line so dicing/polishing tolerance
does not cut into the taper.
"""

import gdsfactory as gf

from ..constants import CONSTANTS
from ..cross_sections import wg
from ..layers import LAYER


@gf.cell
def edge_coupler(
    taper_length: float = CONSTANTS["ec_taper_length"],
    tip_width: float = CONSTANTS["ec_tip_width"],
    width: float = CONSTANTS["wg_width"],
    overhang: float = CONSTANTS["ec_overhang"],
) -> gf.Component:
    """Facet at x = 0, tip pointing -x. Ports: o1 at the tip end (x = -overhang, facing -x,
    the fiber side), o2 at x = taper_length (waveguide side, facing +x).
    A FACET marker line is drawn at x = 0."""
    c = gf.Component()
    tip = c << gf.components.straight(length=overhang, cross_section=wg(width=tip_width))
    tip.dmove((-overhang, 0))
    taper = c << gf.components.taper(length=taper_length, width1=tip_width, width2=width,
                                     cross_section=wg(width=width))
    c.add_port("o1", port=tip.ports["o1"])
    c.add_port("o2", port=taper.ports["o2"])
    c.add_polygon([(-0.5, -20), (0.5, -20), (0.5, 20), (-0.5, 20)], layer=LAYER.FACET)
    # narrow waveguide allowed here (DRC WG.W.2 instead of WG.W.1)
    c.add_polygon([(-overhang, -3), (taper_length, -3), (taper_length, 3), (-overhang, 3)], layer=LAYER.WG_NARROW)
    c.info["taper_length"] = taper_length
    c.info["tip_width"] = tip_width
    c.info["expected_loss_db"] = CONSTANTS["ec_loss_db"]
    return c
