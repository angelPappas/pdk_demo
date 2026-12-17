"""Straight (unfolded) 12-mode Clements mesh chip (16 x 22 mm). Superseded by the folded
layout in mesh12_folded.py, which follows the reference chip (the Ascella supplementary
states that its interferometer is folded); kept as an alternative and for its helpers.

Optical path, left to right:
    12 edge couplers at the fiber pitch (127 um)  ->  S-bend fan to the mesh pitch (20 um)
    ->  12 columns of MZIs  ->  fan back to 127 um  ->  12 edge couplers.
Column c holds MZIs on mode pairs (0,1), (2,3), ... (c even) or (1,2), (3,4), ... (c odd);
the unpaired modes pass straight. One MZI:
    directional coupler | theta heater on the upper arm | directional coupler | phi heater on the upper output
so 66 MZIs and 132 heaters, as in the reference chip.

Electrical: every heater has its own two bond pads (no shared ground, so no crossings on the
single metal layer). Leads leave the heater ends sideways into the coupler regions (where
there are no heaters), go straight up (upper half of the mesh) or down (lower half), and
fan out to a row of pads along the top / bottom chip edge. Within a group of heaters the
lanes are nested (the heater nearest the edge takes the lane nearest the heater), and the
fan-out uses river routing (horizontal levels ordered so that no two wires cross), so the
routing is crossing-free by construction; DRC checks it.

Run from the repository root:
    python -m pdk.sin.layouts.mesh12_chip
writes gds/sin_mesh12_chip.gds and gds/sin_mesh12_pinmap.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import gdsfactory as gf

from .. import pdk  # noqa: F401  (activates the PDK)
from ..cells.bend_s import bend_s
from ..cells.directional_coupler import directional_coupler
from ..cells.edge_coupler import edge_coupler
from ..cells.phase_shifter import bond_pad, phase_shifter
from ..constants import CONSTANTS as C
from ..cross_sections import wg
from ..layers import LAYER

N = 12
P = C["mode_pitch"]
FP = C["fiber_pitch"]
CHIP_L, CHIP_W = C["chip_length"], C["chip_width"]
WIRE = C["metal_route_width"]
LANE = WIRE + 10.0                     # wire pitch in the routing
PAD_P, PAD = C["pad_pitch"], C["pad_size"]
PAD_Y = CHIP_W / 2 - 250.0             # pad-row centre from the chip centre line
FAN_L = 800.0                          # S-bend fan 127 um <-> 20 um
EXIT = 250.0                           # leads turn into the fan-out above |y| = EXIT
OUT = Path(__file__).resolve().parents[3] / "gds"
STRAIGHT_HEATER = 380.0                # heater length that fits 12 straight columns in 22 mm


def row_y(i: int) -> float:
    return (i - (N - 1) / 2) * P


def fiber_y(i: int) -> float:
    return (i - (N - 1) / 2) * FP


def _straight(length: float) -> gf.Component:
    return gf.components.straight(length=length, cross_section=wg())


def _seg(c: gf.Component, a: tuple, b: tuple, w: float = WIRE) -> None:
    """Axis-aligned METAL segment from a to b, extended by w/2 so segments overlap at corners."""
    (x0, y0), (x1, y1) = a, b
    h = w / 2
    xa, xb = sorted((x0, x1))
    ya, yb = sorted((y0, y1))
    c.add_polygon([(xa - h, ya - h), (xb + h, ya - h), (xb + h, yb + h), (xa - h, yb + h)], layer=LAYER.METAL)


# ----------------------------------------------------------------------------- mesh
def mesh(c: gf.Component, x0: float) -> tuple[float, list[dict]]:
    """Place the 12 columns from x0; return the mesh length and the heater leads."""
    dc = directional_coupler()
    ps = phase_shifter(length=STRAIGHT_HEATER)
    if abs(dc.info["port_separation"] - P) > 1e-6:
        raise ValueError("the coupler's port separation must equal the mode pitch")
    l_dc = dc.ports["o3"].dcenter[0]
    l_ps = ps.ports["o2"].dcenter[0]
    l_col = 2 * l_dc + 2 * l_ps
    leads = []
    for col in range(N):
        x = x0 + col * l_col
        pairs = [(i, i + 1) for i in range(col % 2, N - 1, 2)]
        paired = {m for p in pairs for m in p}
        for a, b in pairs:
            for xo in (0.0, l_dc + l_ps):                       # the two couplers
                r = c << dc
                r.dmove((x + xo, row_y(a) + P / 2))
            for xo, kind in ((l_dc, "theta"), (2 * l_dc + l_ps, "phi")):
                h = c << ps
                h.dmove((x + xo, row_y(b)))                     # heater on the upper waveguide
                s = c << _straight(l_ps)
                s.dmove((x + xo, row_y(a)))
                for e in ("e1", "e2"):
                    leads.append(dict(col=col, row=b, kind=kind, lead=e,
                                      x=h.ports[e].dcenter[0], y=row_y(b)))
        for i in set(range(N)) - paired:
            s = c << _straight(l_col)
            s.dmove((x, row_y(i)))
    return N * l_col, leads


def assign_sides(leads: list[dict]) -> None:
    """Upper half of the mesh to the top pads, lower half to the bottom. Odd columns have
    5 heaters per kind with the middle one (row 6) just above the centre line; columns 1,
    5, 9 send it down so that both pad rows get 132 wires."""
    for d in leads:
        up = d["y"] > 0
        if d["row"] == 6 and d["col"] in (1, 5, 9):
            up = False
        d["side"] = 1 if up else -1


def assign_lanes(leads: list[dict]) -> None:
    """Lane x for each lead. Leads of one column, kind and end share a set of lanes going
    outward from the contacts (e1 to the left, e2 to the right); the heater nearest its pad
    edge takes the lane nearest the contact, so the vertical runs never cross a stub."""
    groups: dict[tuple, list[dict]] = {}
    for d in leads:
        groups.setdefault((d.get("band", 0), d["col"], d["kind"], d["lead"], d["side"]), []).append(d)
    first = C["heater_contact"] / 2 + 15.0                     # contact edge to first lane centre: 15 um
    for (band, col, kind, lead, side), g in groups.items():
        g.sort(key=lambda d: -side * d["y"])                   # nearest to its pad edge first
        sgn = -1 if lead == "e1" else 1
        for k, d in enumerate(g):
            d["lane_x"] = d["x"] + sgn * (first + k * LANE)


def route(c: gf.Component, leads: list[dict], x_center: float = CHIP_L / 2, pad_y: float = PAD_Y,
          y0: float = 0.0, prefix: str = "") -> list[dict]:
    """River-route each side's leads to a row of pads centred on x_center at y0 +- pad_y;
    returns the pin map. Horizontal levels start EXIT + 50 um from y0."""
    pins = []
    for side in (1, -1):
        ws = sorted((d for d in leads if d["side"] == side), key=lambda d: d["lane_x"])
        n = len(ws)
        if not n:
            continue
        pads_x = [x_center + (k - (n - 1) / 2) * PAD_P for k in range(n)]
        right = [i for i, d in enumerate(ws) if pads_x[i] > d["lane_x"] + 1e-6]
        left = [i for i, d in enumerate(ws) if pads_x[i] < d["lane_x"] - 1e-6]
        level = {}
        for r, i in enumerate(right):                          # right-movers: first ones highest
            level[i] = EXIT + 50 + (len(right) - 1 - r) * LANE
        for r, i in enumerate(left):                           # left-movers: last ones highest
            level[i] = EXIT + 50 + r * LANE
        for i, d in enumerate(ws):
            h = y0 + side * level.get(i, EXIT + 50)
            px, py = pads_x[i], y0 + side * pad_y
            pts = [(d["x"], d["y"]), (d["lane_x"], d["y"]), (d["lane_x"], h), (px, h), (px, py)]
            for a, b in zip(pts[:-1], pts[1:]):
                if a != b:
                    _seg(c, a, b)
            p = c << bond_pad()
            p.dmove((px, py))
            pins.append(dict(pad=f"{prefix}{'T' if side > 0 else 'B'}{i + 1:03d}", pad_x=round(px, 1), pad_y=py,
                             column=d["col"], mode=d["row"], heater=d["kind"],
                             terminal="left" if d["lead"] == "e1" else "right"))
    return pins


# ----------------------------------------------------------------------------- chip
@gf.cell
def mesh12_chip() -> gf.Component:
    c = gf.Component()
    probe = gf.Component()
    l_mesh, _ = mesh(probe, 0.0)                               # length only
    x0 = (CHIP_L - l_mesh) / 2
    l_mesh, leads = mesh(c, x0)
    x1 = x0 + l_mesh
    ec = edge_coupler()
    l_ec = ec.ports["o2"].dcenter[0]
    for i in range(N):
        dy = row_y(i) - fiber_y(i)
        # left: facet at x = 0
        e = c << ec
        e.dmove((0, fiber_y(i)))
        s = c << _straight(x0 - FAN_L - l_ec)
        s.dmove((l_ec, fiber_y(i)))
        b = c << bend_s(dy=dy, length=FAN_L)
        b.dmove((x0 - FAN_L, fiber_y(i)))
        # right: mirror image
        b = c << bend_s(dy=-dy, length=FAN_L)
        b.dmove((x1, row_y(i)))
        s = c << _straight(x0 - FAN_L - l_ec)
        s.dmove((x1 + FAN_L, fiber_y(i)))
        e = c << ec
        e.drotate(180)
        e.dmove((CHIP_L, fiber_y(i)))
    assign_sides(leads)
    assign_lanes(leads)
    pins = route(c, leads)
    c.info["pins"] = len(pins)
    c.add_polygon([(0, -CHIP_W / 2), (CHIP_L, -CHIP_W / 2), (CHIP_L, CHIP_W / 2), (0, CHIP_W / 2)],
                  layer=LAYER.FLOORPLAN)
    for x in (0, CHIP_L):
        c.add_polygon([(x - 0.5, -CHIP_W / 2), (x + 0.5, -CHIP_W / 2), (x + 0.5, CHIP_W / 2), (x - 0.5, CHIP_W / 2)],
                      layer=LAYER.FACET)
    t = c << gf.components.text(text="SIN_DEMO 12-mode Clements mesh  928 nm", size=150, layer=LAYER.TEXT)
    t.dmove((500, -CHIP_W / 2 + 700))
    _write_pins(pins)
    return c


def _write_pins(pins: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    with open(OUT / "sin_mesh12_pinmap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pins[0]))
        w.writeheader()
        w.writerows(pins)


if __name__ == "__main__":
    chip = mesh12_chip()
    OUT.mkdir(exist_ok=True)
    path = chip.write_gds(OUT / "sin_mesh12_chip.gds")
    print("wrote", path, "|", chip.info["pins"], "pads")
