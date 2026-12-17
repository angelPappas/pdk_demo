"""Thermo-optic phase shifter: straight waveguide with a resistive heater on top of the cladding.

Design (tasks 17-18, simulations/sin/heater.py): Pt heater 6 um wide on a 5 um top cladding
over an 8 um bottom oxide, with air trenches 6-14 um either side of the heated waveguide.
Local finite-volume solver: P_pi ~ 70 mW (independent of length), 1.8 % of the heating at a
neighbour 20 um away.

Layout, along x:
    | lead | heated length | lead |
METAL contacts cover heater_contact um at each heater end (METAL on HEATER = electrical
contact), so the resistive part is exactly `length`. Trenches (DEEP_TRENCH) run along the
resistive part only, so leads and routing never cross them.
"""

import gdsfactory as gf

from ..constants import CONSTANTS
from ..cross_sections import wg
from ..layers import LAYER


@gf.cell
def phase_shifter(
    length: float = CONSTANTS["heater_length"],
    heater_width: float = CONSTANTS["heater_width"],
    lead: float = CONSTANTS["heater_lead"],
    contact: float = CONSTANTS["heater_contact"],
    trench: bool = True,
    trench_offset: float = CONSTANTS["trench_offset"],
    trench_width: float = CONSTANTS["trench_width"],
) -> gf.Component:
    """Optical ports o1 (x = 0) and o2 (x = length + 2 lead) on y = 0.
    Electrical ports e1 / e2 at the centres of the left / right contacts."""
    if contact > lead:
        raise ValueError("contact must fit in the lead")
    c = gf.Component()
    total = length + 2 * lead
    w = c << gf.components.straight(length=total, cross_section=wg())
    c.add_ports(w.ports)
    x0, x1 = lead, lead + length                               # resistive part
    hw = heater_width / 2
    c.add_polygon([(x0 - contact, -hw), (x1 + contact, -hw), (x1 + contact, hw), (x0 - contact, hw)],
                  layer=LAYER.HEATER)
    for xa, xb, name in ((x0 - contact, x0, "e1"), (x1, x1 + contact, "e2")):
        c.add_polygon([(xa, -10), (xb, -10), (xb, 10), (xa, 10)], layer=LAYER.METAL)
        c.add_port(name, center=((xa + xb) / 2, 0), width=contact, orientation=90,
                   layer=LAYER.METAL, port_type="electrical")
    if trench:
        for s in (-1, 1):
            ya, yb = sorted((s * trench_offset, s * (trench_offset + trench_width)))
            c.add_polygon([(x0, ya), (x1, ya), (x1, yb), (x0, yb)], layer=LAYER.DEEP_TRENCH)
    c.info["heated_length"] = length
    c.info["length"] = total
    return c


@gf.cell
def bond_pad(size: float = CONSTANTS["pad_size"]) -> gf.Component:
    """Square METAL pad with a PAD_OPEN window 5 um inside each edge; port e1 at the centre."""
    c = gf.Component()
    h = size / 2
    c.add_polygon([(-h, -h), (h, -h), (h, h), (-h, h)], layer=LAYER.METAL)
    o = h - 5
    c.add_polygon([(-o, -o), (o, -o), (o, o), (-o, o)], layer=LAYER.PAD_OPEN)
    c.add_port("e1", center=(0, 0), width=size, orientation=90, layer=LAYER.METAL, port_type="electrical")
    return c
