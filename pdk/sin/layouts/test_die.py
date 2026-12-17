"""Test die for the SiN 12-mode chip: directional couplers and heaters, folded like the chip (5 x 15 mm).

Every structure is folded: inputs and outputs are on the left facet (edge couplers at 127 um
pitch), and the outputs make a concentric U-turn at the right end of the structure and run back
above it. Each fiber carries a label (in1, in2, ..., out1, out2, ...): outN continues inN's row
after the structure. Heater pads sit next to their structure, for probe needles.

Directional couplers (the chip's coupler: 20 um port separation, same S-bends)
  DC-L   straight length 0, 80, 157.3 (design), 240, 400 um at the design gap: bar/cross
         oscillation -> coupling per um and the S-bends' share
  DC-G   gap 1.05, 1.20 um at the design length (smaller gaps break the 1.0 um DRC rule)
  UMZI   two design couplers with 100 / 200 um extra length in one arm: fringes over a laser
         sweep, whose extinction measures the split ratio precisely
Heaters (the chip's phase shifter: Pt on 5 um cladding, trenches 6-14 um either side)
  MZI-H  MZI with a 250, 1000, 2000 um heater, and 1000 um without trenches: P_pi (expected
         independent of length), V_pi, extinction, trench effect
  XT     two heated MZIs stacked as in the mesh (the upper MZI's unheated arm between the
         heaters), heaters 40 (as in the mesh) and 160 um apart, and 40 um without trenches:
         heat one, read the other -> thermal crosstalk
  KELVIN 1000 um heater strip with two current and two voltage pads: film resistivity
Numbering of structures, fibers and pads starts at 1; gds/sin_test_die_pinmap.csv lists every pad.

Run from the repository root:
    python -m pdk.sin.layouts.test_die      -> gds/sin_test_die.gds, gds/sin_test_die_pinmap.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import gdsfactory as gf
import numpy as np

from .. import pdk  # noqa: F401  (activates the PDK)
from ..cells.bend_euler import bend_euler_180
from ..cells.bend_s import bend_s
from ..cells.directional_coupler import directional_coupler
from ..cells.edge_coupler import edge_coupler
from ..cells.phase_shifter import bond_pad, phase_shifter
from ..constants import CONSTANTS as C
from ..cross_sections import wg
from ..layers import LAYER

DIE_L, DIE_W = 5000.0, 15000.0
P, FP = C["mode_pitch"], C["fiber_pitch"]
WIRE = C["metal_route_width"]
PAD = C["pad_size"]
IO_FAN = 400.0                 # S-bend fans 127 <-> 20 um
PAD_OFF = 250.0                # pad centre from the row centre line (up or down)
RB = C["wg_radius"]            # smallest U-turn footprint radius
GAP = 150.0                    # spacing between structures
X_BLOCK = 1300.0               # x of the structures' left ends
OUT = Path(__file__).resolve().parents[3] / "gds"


# ------------------------------------------------------------------ helpers
def _straight(length: float) -> gf.Component:
    return gf.components.straight(length=length, cross_section=wg())


def _text(c, s, xy, size=40):
    t = c << gf.components.text(text=s, size=size, layer=LAYER.TEXT)
    t.dmove(xy)


def _wire(c, x, y0, y1):
    """Vertical METAL wire of width WIRE at x from y0 to y1."""
    a, b = sorted((y0, y1))
    c.add_polygon([(x - WIRE / 2, a), (x + WIRE / 2, a), (x + WIRE / 2, b), (x - WIRE / 2, b)], layer=LAYER.METAL)


class Pads:
    """Places pads with labels and collects the pin map."""

    def __init__(self, c):
        self.c, self.rows = c, []

    def add(self, x, y, structure, terminal, contact_y):
        name = f"P{len(self.rows) + 1:03d}"
        p = self.c << bond_pad()
        p.dmove((x, y))
        _wire(self.c, x, contact_y, y)
        _text(self.c, name, (x + PAD / 2 + 8, y - 12), 25)
        self.rows.append(dict(pad=name, pad_x=round(x, 1), pad_y=round(y, 1), structure=structure, terminal=terminal))


def _fiber(c, fy, x_port, y_port, tag):
    """Edge coupler at the left facet (y = fy), straight, and S-bend fan to (x_port, y_port)."""
    ec = edge_coupler()
    l_ec = ec.ports["o2"].dcenter[0]
    e = c << ec
    e.dmove((0, fy))
    s = c << _straight(x_port - IO_FAN - l_ec)
    s.dmove((l_ec, fy))
    b = c << bend_s(dy=y_port - fy, length=IO_FAN) if abs(y_port - fy) > 1e-6 else c << _straight(IO_FAN)
    b.dmove((x_port - IO_FAN, fy))
    _text(c, tag, (l_ec + 50, fy + 10), 25)


def _io_folded(c, ref, y_c, clear_top, label) -> float:
    """Inputs: the block's left ports to n fibers centred on y_c. Outputs: each right port turns
    back (concentric 180-degree Euler bends with a common centre, the top row innermost, so rows
    of any spacing stay nested) above `clear_top`, runs back
    left above the block, and fans into n more fibers above the inputs. Returns the highest y used."""
    n = len([p for p in ref.ports if p.name.startswith("l")])
    lp = [ref.ports[f"l{k + 1}"].dcenter for k in range(n)]
    rp = [ref.ports[f"r{k + 1}"].dcenter for k in range(n)]
    for k, (x, y) in enumerate(lp):
        _fiber(c, y_c + (k - (n - 1) / 2) * FP, x, y, f"in{k + 1}")
    x_l = lp[0][0]
    x_turn = rp[0][0] + 20.0
    y_top_row = rp[-1][1]
    r0 = max(RB, (clear_top + 40.0 - y_top_row) / 2)
    ret = []
    for k, (x, y) in enumerate(rp):
        rk = r0 + (y_top_row - y)                              # common centre: rows stay nested
        s = c << _straight(x_turn - x)
        s.dmove((x, y))
        u = c << bend_euler_180(radius=rk)
        u.dmove((x_turn, y))
        y_ret = y + 2 * rk
        back = c << _straight(x_turn - x_l)
        back.dmove((x_l, y_ret))
        ret.append((k, y_ret))
    ret.sort(key=lambda t: t[1])                               # lowest return row first
    y_in_top = y_c + (n - 1) / 2 * FP
    y_out_c = max(np.mean([y for _, y in ret]), y_in_top + FP + (n - 1) / 2 * FP)
    for j, (k, y_ret) in enumerate(ret):
        _fiber(c, y_out_c + (j - (n - 1) / 2) * FP, x_l, y_ret, f"out{k + 1}")
    top = max(y_out_c + (n - 1) / 2 * FP, ret[-1][1])
    _text(c, label, (edge_coupler().ports["o2"].dcenter[0] + 50, top + 60), 35)
    return top + 110


def _place(c, block, y_c):
    """Put a block's left end at X_BLOCK and centre its rows on y_c; returns the reference."""
    n = len([p for p in block.ports if p.name.startswith("l")])
    x0 = block.ports["l1"].dcenter[0]
    y_mid = (block.ports["l1"].dcenter[1] + block.ports[f"l{n}"].dcenter[1]) / 2
    r = c << block
    r.dmove((X_BLOCK - x0, y_c - y_mid))
    return r


# ------------------------------------------------------------------ blocks (rows at y = 0 and y = P)
def _ports(b, xl, xr):
    for k, y in ((1, 0.0), (2, P)):
        b.add_port(f"l{k}", center=(xl, y), width=C["wg_width"], orientation=180, layer=LAYER.WG)
        b.add_port(f"r{k}", center=(xr, y), width=C["wg_width"], orientation=0, layer=LAYER.WG)


def dc_block(length: float, gap: float) -> gf.Component:
    b = gf.Component()
    d = b << directional_coupler(length=length, gap=gap)
    d.dmove((0, P / 2))
    _ports(b, 0.0, d.ports["o3"].dcenter[0])
    return b


def _detour_dy(extra: float, ls: float) -> float:
    """S-bend height so that an up-and-back detour (two S-bends of length ls) adds `extra` um."""
    lo, hi = 1.0, ls**2 / (2 * np.pi * C["wg_radius_min"])     # hi: tightest S-bend allowed
    for _ in range(60):
        mid = (lo + hi) / 2
        if 2 * (bend_s(dy=mid, length=ls).info["path_length"] - ls) < extra:
            lo = mid
        else:
            hi = mid
    if hi - lo > 1e-3 or abs(2 * (bend_s(dy=lo, length=ls).info["path_length"] - ls) - extra) > 0.01:
        raise ValueError(f"a detour of {extra} um does not fit in S-bends of {ls} um")
    return round((lo + hi) / 2, 3)


def umzi_block(extra: float) -> tuple[gf.Component, float]:
    """Two design couplers; the upper arm makes a detour up and back that adds `extra` um."""
    b = gf.Component()
    dc = directional_coupler()
    l_dc = dc.ports["o3"].dcenter[0]
    ls, flat = 400.0, 100.0
    dy = _detour_dy(extra, ls)
    span = 2 * ls + flat
    for x in (0.0, l_dc + span):
        r = b << dc
        r.dmove((x, P / 2))
    s = b << _straight(span)
    s.dmove((l_dc, 0))
    up = b << bend_s(dy=dy, length=ls)
    up.dmove((l_dc, P))
    s = b << _straight(flat)
    s.dmove((l_dc + ls, P + dy))
    dn = b << bend_s(dy=-dy, length=ls)
    dn.dmove((l_dc + ls + flat, P + dy))
    _ports(b, 0.0, 2 * l_dc + span)
    return b, dy


def heater_mzi_block(length: float, trench: bool = True) -> tuple[gf.Component, dict]:
    """Design coupler, heater on the upper arm (straight lower arm), design coupler.
    Returns the block and the heater's contact positions (block coordinates)."""
    b = gf.Component()
    dc, ps = directional_coupler(), phase_shifter(length=length, trench=trench)
    l_dc, l_ps = dc.ports["o3"].dcenter[0], ps.ports["o2"].dcenter[0]
    for x in (0.0, l_dc + l_ps):
        r = b << dc
        r.dmove((x, P / 2))
    h = b << ps
    h.dmove((l_dc, P))
    s = b << _straight(l_ps)
    s.dmove((l_dc, 0))
    _ports(b, 0.0, 2 * l_dc + l_ps)
    return b, {e: h.ports[e].dcenter for e in ("e1", "e2")}


def xtalk_block(spacing: float, trench: bool = True) -> tuple[gf.Component, dict]:
    """Two heated MZIs (1000 um heaters), the upper one shifted so the heaters are `spacing`
    apart; the upper MZI's unheated arm lies between the heaters, as in the mesh."""
    b = gf.Component()
    one, cts = heater_mzi_block(1000.0, trench)
    lo = b << one
    hi = b << one
    hi.dmove((0, spacing))                        # heaters at y = P and y = P + spacing; the upper
                                                  # MZI's unheated arm (y = spacing) lies between
    xl, xr = one.ports["l1"].dcenter[0], one.ports["r1"].dcenter[0]
    for k, y in enumerate((0.0, P, spacing, spacing + P), start=1):
        b.add_port(f"l{k}", center=(xl, y), width=C["wg_width"], orientation=180, layer=LAYER.WG)
        b.add_port(f"r{k}", center=(xr, y), width=C["wg_width"], orientation=0, layer=LAYER.WG)
    contacts = {("victim", e): cts[e] for e in ("e1", "e2")}
    contacts.update({("aggressor", e): (cts[e][0], cts[e][1] + spacing) for e in ("e1", "e2")})
    return b, contacts


# ------------------------------------------------------------------ die
@gf.cell
def sin_test_die() -> gf.Component:
    c = gf.Component()
    pads = Pads(c)
    top = -DIE_W / 2 + 300.0                                   # highest y used so far
    n = 0

    def row(label):
        nonlocal n
        n += 1
        return f"{n}. {label}"

    def start(n_rows, below=0.0):
        """y_c of the next structure: its fibers and anything below it clear the previous one."""
        return top + GAP + max((n_rows - 1) / 2 * FP, below)

    # --- directional couplers
    for length in (0.0, 80.0, C["dc_length"], 240.0, 400.0):
        y = start(2)
        r = _place(c, dc_block(length, C["dc_gap"]), y)
        top = _io_folded(c, r, y, y + P / 2 + 10, row(f"DC-L  L = {length:g} um  gap = {C['dc_gap']:g} um"))
    for gap in (1.05, 1.20):
        y = start(2)
        r = _place(c, dc_block(C["dc_length"], gap), y)
        top = _io_folded(c, r, y, y + P / 2 + 10, row(f"DC-G  L = {C['dc_length']:g} um  gap = {gap:g} um"))
    for extra in (100.0, 200.0):
        blk, dy = umzi_block(extra)
        y = start(2)
        r = _place(c, blk, y)
        top = _io_folded(c, r, y, y + P / 2 + dy + 10, row(f"UMZI  dL = {extra:g} um"))

    # --- heated MZIs: pads below the structure, outputs return above it
    below = P / 2 + PAD_OFF + PAD / 2
    for length, trench in ((250.0, True), (1000.0, True), (2000.0, True), (1000.0, False)):
        blk, cts = heater_mzi_block(length, trench)
        y = start(2, below)
        r = _place(c, blk, y)
        name = row(f"MZI-H  heater {length:g} um{'' if trench else '  no trench'}")
        dx, dy_ = r.dcenter[0] - blk.dcenter[0], r.dcenter[1] - blk.dcenter[1]
        for e, term in (("e1", "left"), ("e2", "right")):
            x, yy = cts[e][0] + dx, cts[e][1] + dy_
            pads.add(x, y - P / 2 - PAD_OFF, name, f"heater {term}", yy)
        top = _io_folded(c, r, y, y + P / 2 + 20, name)

    # --- crosstalk pairs: victim pads below, aggressor pads above, outputs return above the pads
    for spacing, trench in ((40.0, True), (160.0, True), (40.0, False)):
        blk, cts = xtalk_block(spacing, trench)
        y = start(4, spacing / 2 + below)
        r = _place(c, blk, y)
        name = row(f"XT  heaters {spacing:g} um apart{'' if trench else '  no trench'}")
        dx, dy_ = r.dcenter[0] - blk.dcenter[0], r.dcenter[1] - blk.dcenter[1]
        pad_top = y
        for (who, e), (x, yy) in cts.items():
            term = f"{who} heater {'left' if e == 'e1' else 'right'}"
            ypad = (yy + dy_ - P - PAD_OFF) if who == "victim" else (yy + dy_ + PAD_OFF)
            pads.add(x + dx, ypad, name, term, yy + dy_)
            pad_top = max(pad_top, ypad + PAD / 2)
        top = _io_folded(c, r, y, pad_top + 20, name)

    # --- Kelvin structure: heater strip, current pads below, voltage taps above
    name = row("KELVIN  heater 1000 um  taps 500 um apart")
    y = top + GAP + PAD_OFF + PAD / 2
    hw, L, x0 = C["heater_width"], 1000.0, X_BLOCK + 500.0
    c.add_polygon([(x0 - 20, y - hw / 2), (x0 + L + 20, y - hw / 2), (x0 + L + 20, y + hw / 2), (x0 - 20, y + hw / 2)],
                  layer=LAYER.HEATER)
    for xc, term in ((x0 - 10, "current +"), (x0 + L + 10, "current -")):
        c.add_polygon([(xc - 10, y - 10), (xc + 10, y - 10), (xc + 10, y + 10), (xc - 10, y + 10)], layer=LAYER.METAL)
        pads.add(xc, y - PAD_OFF, name, term, y)
    for xc, term in ((x0 + 250, "voltage +"), (x0 + 750, "voltage -")):
        c.add_polygon([(xc - 2.5, y - hw / 2), (xc + 2.5, y - hw / 2), (xc + 2.5, y + 10), (xc - 2.5, y + 10)],
                      layer=LAYER.METAL)                            # 5 um tap across the strip
        pads.add(xc, y + PAD_OFF, name, term, y + 5)
    _text(c, name, (x0 - 500, y - PAD_OFF - PAD / 2 - 60), 35)
    y += PAD_OFF + PAD / 2

    if y > DIE_W / 2 - 200:
        raise ValueError(f"structures reach y = {y:.0f}, beyond the die")
    c.add_polygon([(0, -DIE_W / 2), (DIE_L, -DIE_W / 2), (DIE_L, DIE_W / 2), (0, DIE_W / 2)], layer=LAYER.FLOORPLAN)
    c.add_polygon([(-0.5, -DIE_W / 2), (0.5, -DIE_W / 2), (0.5, DIE_W / 2), (-0.5, DIE_W / 2)], layer=LAYER.FACET)
    _text(c, "SIN_DEMO test die  928 nm", (800, -DIE_W / 2 + 120), 80)
    c.info["pads"] = len(pads.rows)
    c.info["structures"] = n
    c.info["top_y"] = round(y, 1)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "sin_test_die_pinmap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pads.rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(pads.rows)
    return c


if __name__ == "__main__":
    die = sin_test_die()
    path = die.write_gds(OUT / "sin_test_die.gds")
    print("wrote", path, "|", dict(die.info))