"""Test die for the SiN 12-mode chip: one 10 x 10 mm die with the building blocks measured
on their own. All light goes in and out through edge couplers at the 127 um fiber pitch.

From bottom to top:
  EC_REF     straight waveguides facet to facet (edge-coupler loss reference: 2 x EC + 10 mm wg)
  CUTBACK    loop-backs (in and out on the left facet, fibers 254 um apart) with 2, 6, 12 and
             18 mm of waveguide and the same two 90-degree bends -> propagation loss
  BENDS      loop-backs of the same total length (16 mm) with 0, 2, 4 and 8 bumps (4 Euler bends each)
             -> loss per bend
  DC         directional couplers facet to facet: straight length 147.3 / 157.3 / 167.3 um and
             gap 1.05 / 1.10 um (smaller gaps would break the 1.0 um spacing rule) -> split vs length and gap
  MZI        one MZI exactly as in the mesh (theta and phi heaters, trenches) -> P_pi, V_pi,
             extinction ratio
  XTALK      two such MZIs at the mesh pitch (20 um) -> thermal crosstalk (task 18)
Heaters are wired to pads along the top edge, with the same routing as the chip.

Run from the repository root:
    python -m pdk.sin.layouts.test_die      -> gds/sin_test_die.gds, gds/sin_test_die_pinmap.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import gdsfactory as gf

from .. import pdk  # noqa: F401  (activates the PDK)
from ..cells.bend_euler import bend_euler
from ..cells.bend_s import bend_s
from ..cells.directional_coupler import directional_coupler
from ..cells.edge_coupler import edge_coupler
from ..cells.phase_shifter import phase_shifter
from ..constants import CONSTANTS as C
from ..layers import LAYER
from .mesh12_chip import _straight, assign_lanes, route

DIE_L, DIE_W = 10000.0, 10000.0
FP, P = C["fiber_pitch"], C["mode_pitch"]
FAN_L = 400.0
OUT = Path(__file__).resolve().parents[3] / "gds"


# ------------------------------------------------------------------ helpers
def _walk(c: gf.Component, port: gf.Port, steps: list) -> gf.Port:
    """Continue a waveguide from `port`. steps: ("S", length), ("L",) / ("R",) = 90-degree
    Euler bend to the left / right. Returns the new end port."""
    for st in steps:
        if st[0] == "S":
            if st[1] <= 1e-9:
                continue
            r = c << _straight(st[1])
            r.connect("o1", port, allow_type_mismatch=True)
        else:
            r = c << bend_euler()
            r.connect("o1", port, allow_type_mismatch=True, mirror=(st[0] == "R"))
        port = r.ports["o2"]
    return port


def _start(x: float, y: float) -> gf.Port:
    """A port at (x, y) that a waveguide heading +x connects to."""
    return gf.Port("p", center=(x, y), width=C["wg_width"], orientation=0, layer=LAYER.WG)


def _bend_size() -> float:
    return C["wg_radius"]                                     # 90-degree Euler footprint (dx = dy)


def _bend_length() -> float:
    return float(bend_euler().info["length"])


def _block_io(c: gf.Component, block: gf.Component, y_c: float, label: str) -> None:
    """Place `block` (optical ports o-left / o-right on rows at the mesh pitch) centred at
    y_c and connect every row to its own edge coupler on each facet via S-bend fans."""
    lp = sorted([p for p in block.ports if p.port_type == "optical" and p.orientation == 180], key=lambda p: p.dcenter[1])
    rp = sorted([p for p in block.ports if p.port_type == "optical" and p.orientation == 0], key=lambda p: p.dcenter[1])
    ref = c << block
    ys = [p.dcenter[1] for p in lp]
    xl = (DIE_L - (rp[0].dcenter[0] - lp[0].dcenter[0])) / 2
    ref.dmove((xl - lp[0].dcenter[0], y_c - (ys[0] + ys[-1]) / 2))
    ec = edge_coupler()
    l_ec = ec.ports["o2"].dcenter[0]
    for plist, side in ((sorted([p for p in ref.ports if p.port_type == "optical" and p.orientation == 180],
                                key=lambda p: p.dcenter[1]), -1),
                        (sorted([p for p in ref.ports if p.port_type == "optical" and p.orientation == 0],
                                key=lambda p: p.dcenter[1]), 1)):
        n = len(plist)
        for k, p in enumerate(plist):
            fy = y_c + (k - (n - 1) / 2) * FP
            px, py = p.dcenter
            if side < 0:
                e = c << ec
                e.dmove((0, fy))
                s = c << _straight(px - FAN_L - l_ec)
                s.dmove((l_ec, fy))
                b = c << bend_s(dy=py - fy, length=FAN_L) if abs(py - fy) > 1e-6 else c << _straight(FAN_L)
                b.dmove((px - FAN_L, fy))
            else:
                b = c << bend_s(dy=fy - py, length=FAN_L) if abs(py - fy) > 1e-6 else c << _straight(FAN_L)
                b.dmove((px, py))
                s = c << _straight(DIE_L - l_ec - px - FAN_L)
                s.dmove((px + FAN_L, fy))
                e = c << ec
                e.drotate(180)
                e.dmove((DIE_L, fy))
    _text(c, label, (DIE_L / 2 - 1500, y_c + 120))


def _text(c, s, xy, size=40):
    t = c << gf.components.text(text=s, size=size, layer=LAYER.TEXT)
    t.dmove(xy)


# ------------------------------------------------------------------ blocks
def _rows_block(n_rows: int, length: float) -> gf.Component:
    """n straight rows at the mesh pitch, ports exposed (used for the EC reference)."""
    b = gf.Component()
    for i in range(n_rows):
        r = b << _straight(length)
        r.dmove((0, i * P))
        b.add_port(f"l{i}", port=r.ports["o1"])
        b.add_port(f"r{i}", port=r.ports["o2"])
    return b


def _dc_block(length: float, gap: float) -> gf.Component:
    b = gf.Component()
    r = b << directional_coupler(length=length, gap=gap)
    r.dmove((0, P / 2))
    for name, new in (("o1", "l0"), ("o2", "l1"), ("o4", "r0"), ("o3", "r1")):
        b.add_port(new, port=r.ports[name])
    return b


def _mzi_block(n_mzi: int, leads: list, x0: float, y0: float) -> gf.Component:
    """n_mzi MZIs (as in the mesh) stacked at the mesh pitch; collects the heater leads in
    absolute die coordinates (block placed with its lower-left row port at (x0, y0))."""
    b = gf.Component()
    dc, ps = directional_coupler(), phase_shifter()
    l_dc, l_ps = dc.ports["o3"].dcenter[0], ps.ports["o2"].dcenter[0]
    for m in range(n_mzi):
        ya, yb = 2 * m * P, (2 * m + 1) * P
        for xo in (0.0, l_dc + l_ps):
            r = b << dc
            r.dmove((xo, ya + P / 2))
        for xo, kind in ((l_dc, "theta"), (2 * l_dc + l_ps, "phi")):
            h = b << ps
            h.dmove((xo, yb))
            s = b << _straight(l_ps)
            s.dmove((xo, ya))
            for e in ("e1", "e2"):
                ex = h.ports[e].dcenter[0]
                leads.append(dict(col=0, row=2 * m + 1, kind=kind, lead=e, x=x0 + ex, y=y0 + yb, side=1))
        for row, y in ((2 * m, ya), (2 * m + 1, yb)):
            b.add_port(f"l{row}", center=(0, y), width=C["wg_width"], orientation=180, layer=LAYER.WG)
            b.add_port(f"r{row}", center=(2 * l_dc + 2 * l_ps, y), width=C["wg_width"], orientation=0, layer=LAYER.WG)
    return b


# ------------------------------------------------------------------ loop-backs
def _loopback(c: gf.Component, y_in: float, reach: float, bumps: int = 0, total: float | None = None) -> float:
    """In at the left facet at y_in, out at y_in + 2 * FP (one fiber skipped).
    Outgoing arm heading +x, optional `bumps` (each: right, left, left, right = down and back
    up by 2 bend footprints, plus 20 um), a U-turn up (left, straight, left) at x = reach, and
    the return arm back to the facet. With `total`, the outgoing straight is set so that the
    waveguide length (edge couplers excluded) equals `total`. Returns that length."""
    ec = edge_coupler()
    l_ec = ec.ports["o2"].dcenter[0]
    R, lb, gap = _bend_size(), _bend_length(), 20.0
    up = 2 * FP - 2 * R
    if up < 0:
        raise ValueError("fibers too close for the U-turn")
    if total is not None:
        # length = a + bumps*(4 lb + gap) + 2 lb + up + back,  back = a + bumps*(4R + gap) + R... solved for a
        span = bumps * (4 * R + gap)
        # x of the U-turn start = l_ec + a + span; back straight = (l_ec + a + span + R) - l_ec - R ... see below
        a = (total - bumps * (4 * lb + gap) - 2 * lb - up - span) / 2
    else:
        a = reach - l_ec - R - bumps * (4 * R + gap)
    if a < 0:
        raise ValueError(f"loop-back does not fit: outgoing straight {a:.0f} um < 0")
    for y in (y_in, y_in + 2 * FP):
        e = c << ec
        e.dmove((0, y))
    steps = [("S", a)]
    for _ in range(bumps):
        steps += [("R",), ("L",), ("L",), ("R",), ("S", gap)]
    end = _walk(c, _start(l_ec, y_in), steps + [("L",), ("S", up), ("L",)])
    back = end.dcenter[0] - l_ec
    _walk(c, end, [("S", back)])
    return a + bumps * (4 * lb + gap) + 2 * lb + up + back


# ------------------------------------------------------------------ die
@gf.cell
def sin_test_die() -> gf.Component:
    c = gf.Component()
    y = -DIE_W / 2 + 500
    info = []

    # EC reference
    _block_io(c, _rows_block(2, 2000), y + FP / 2, "EC_REF: 2 x edge coupler + 10 mm")
    info.append(("EC_REF", y))
    y += 2 * FP + 200

    # cutback
    for reach in (1600, 3600, 6600, 9600):
        L = _loopback(c, y, reach)
        _text(c, f"CUTBACK L={L / 1000:.1f} mm", (300, y + 2 * FP + 40), 30)
        y += 2 * FP + 150

    # bends, same length
    total = 16000.0
    for nb in (0, 2, 4, 8):
        y += 2 * _bend_size() + 20 if nb else 0                   # bumps go down by 2R
        L = _loopback(c, y, 0, bumps=nb, total=total)
        _text(c, f"BENDS n90={4 * nb + 2} L={L / 1000:.2f} mm", (300, y + 2 * FP + 40), 30)
        y += 2 * FP + 150

    # directional couplers
    y += 100
    for length, gap in ((147.3, C["dc_gap"]), (C["dc_length"], C["dc_gap"]), (167.3, C["dc_gap"]),
                        (C["dc_length"], 1.05), (C["dc_length"], 1.10)):
        _block_io(c, _dc_block(length, gap), y, f"DC L={length:g} gap={gap:g}")
        y += FP + 200

    # MZI and crosstalk pair, with pads on the top edge
    leads = []
    for n_mzi, label in ((1, "MZI"), (2, "XTALK")):
        y += 150
        blk_probe = _mzi_block(n_mzi, [], 0, 0)
        w = blk_probe.ports[f"r0"].dcenter[0]
        x0 = (DIE_L - w) / 2
        y0 = y - (2 * n_mzi - 1) * P / 2
        blk = _mzi_block(n_mzi, leads, x0, y0)
        _block_io(c, blk, y, label)
        y += (2 * n_mzi) * FP / 2 + 200
    for d in leads:
        d["side"] = 1
    assign_lanes(leads)
    y_top = max(d["y"] for d in leads) + 30                 # wires turn above the highest heater
    pad_row = DIE_W / 2 - 250
    if y_top + 300 + len(leads) * 25 > pad_row - 100:
        raise ValueError("no room between the MZIs and the pad row")
    pins = route(c, leads, x_center=DIE_L / 2, pad_y=pad_row - y_top, y0=y_top - 250)
    c.add_polygon([(0, -DIE_W / 2), (DIE_L, -DIE_W / 2), (DIE_L, DIE_W / 2), (0, DIE_W / 2)], layer=LAYER.FLOORPLAN)
    for x in (0, DIE_L):
        c.add_polygon([(x - 0.5, -DIE_W / 2), (x + 0.5, -DIE_W / 2), (x + 0.5, DIE_W / 2), (x - 0.5, DIE_W / 2)],
                      layer=LAYER.FACET)
    _text(c, "SIN_DEMO test die 928 nm", (DIE_L - 3000, -DIE_W / 2 + 150), 100)
    c.info["pins"] = len(pins)
    c.info["top_y"] = y
    if y > DIE_W / 2 - 600:
        raise ValueError(f"structures reach y = {y:.0f}, too close to the pad row")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "sin_test_die_pinmap.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(pins[0]))
        wr.writeheader()
        wr.writerows(pins)
    return c


if __name__ == "__main__":
    die = sin_test_die()
    path = die.write_gds(OUT / "sin_test_die.gds")
    print("wrote", path, "|", die.info["pins"], "pads | structures up to y =", round(die.info["top_y"]))
