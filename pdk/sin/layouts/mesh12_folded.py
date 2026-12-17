"""Folded 12-mode Clements mesh chip (16 x 22 mm), after Quandela's Ascella / QuiX processor.

The Ascella supplementary (Maring et al. 2024, S-IV) states that the interferometer "is not
laid out in a straight manner, but is folded to increase compacity", and that the chip has
126 thermo-optic phase shifters. This layout:

  * Unit cell  phi -> DC -> theta -> DC  (phi on the upper input arm). The 6 phi of the first
    column act on the input modes only; with single photons in Fock states an input phase is a
    global phase, so they are left out: 66 theta + 60 phi = 126 heaters, as in Ascella.
  * Lower band: columns 0-5 left to right. Fold. Upper band: columns 6-11 right to left.
    Inputs and outputs are both on the left facet (two fiber arrays at 127 um pitch).
  * Heaters 1 mm long (as in the QuiX chips), trenches either side, 20 um mode pitch.

Fold with equal path lengths. Twelve waveguides turning together at a fixed pitch p gain a
length difference proportional to p and to the turning angle (inner paths are shorter), so a
plain U-turn would give the inner mode ~0.7 mm (~3.8 ps) less than the outer one. Here the fold
turns left, right, left, left (net 180 deg): three left turns at the 20 um pitch and one right
turn at 60 um pitch, where the outer/inner roles swap. With every bend a scaled Euler bend
(length proportional to its footprint radius) the differences cancel exactly when the right
turn's pitch is three times the left turns' pitch. The only residue comes from the two S-bend
fans (20 <-> 60 um), which lengthen the outer paths slightly; delay_table() reports it.

Electrical: lower-band heaters are wired to pads on the bottom edge, upper-band heaters to the
top edge (no wire crosses the other band). Same nested lanes and river routing as the straight
chip, so the routing is crossing-free; DRC and connectivity are checked after generation.

Self-contained: this file and the PDK cells (pdk/sin/cells) build the chip.
Numbering on the layout and in the CSVs starts at 1 (modes 1-12, columns 1-12); the code
inside counts from 0.

Run from the repository root:
    python -m pdk.sin.layouts.mesh12_folded
writes gds/sin_mesh12_folded.gds, gds/sin_mesh12_folded_pinmap.csv, gds/sin_mesh12_folded_delays.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import gdsfactory as gf
import numpy as np

from .. import pdk  # noqa: F401  (activates the PDK)
from ..cells.bend_euler import bend_euler
from ..cells.bend_s import bend_s
from ..cells.directional_coupler import directional_coupler
from ..cells.edge_coupler import edge_coupler
from ..cells.phase_shifter import bond_pad, phase_shifter
from ..constants import CONSTANTS as C
from ..cross_sections import wg
from ..layers import LAYER

N = 12                        # modes
P = C["mode_pitch"]           # 20 um waveguide pitch in the mesh
FP = C["fiber_pitch"]         # 127 um fiber-array pitch
CHIP_L, CHIP_W = C["chip_length"], C["chip_width"]
WIRE = C["metal_route_width"]
LANE = WIRE + 10.0            # wire pitch in the routing
PAD_P = C["pad_pitch"]
PAD_SIZE = C["pad_size"]
EXIT = 250.0                  # wires leave a band and turn into the fan-out beyond +-EXIT of its centre
OUT = Path(__file__).resolve().parents[3] / "gds"

Q = 3 * P                     # pitch of the right turn in the fold (cancels the three left turns)
RB = C["wg_radius"]           # footprint radius of the innermost bend
L_FAN = 1200.0                # S-bend fans 20 <-> 60 um in the fold
S_RISE = 700.0                # straight between the third and fourth turn (sets the band spacing)
S_END = 200.0                 # straight between a band and the fold (room for end lanes)
IO_FAN = 800.0                # S-bend fans 127 <-> 20 um at the facet
X0 = 2000.0                   # start of the lower band
Y_L = -1500.0                 # lower-band centre line
NG = C["wg_ng"]


# ----------------------------------------------------------------------------- helpers
def _straight(length: float) -> gf.Component:
    return gf.components.straight(length=length, cross_section=wg())


def _seg(c: gf.Component, a: tuple, b: tuple, w: float = WIRE) -> None:
    """Axis-aligned METAL segment from a to b, extended by w/2 so segments overlap at corners."""
    (x0, y0), (x1, y1) = a, b
    h = w / 2
    xa, xb = sorted((x0, x1))
    ya, yb = sorted((y0, y1))
    c.add_polygon([(xa - h, ya - h), (xb + h, ya - h), (xb + h, yb + h), (xa - h, yb + h)], layer=LAYER.METAL)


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


def route(c: gf.Component, leads: list[dict], x_center: float = CHIP_L / 2, pad_y: float = CHIP_W / 2 - 250.0,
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
            name = f"{prefix}{'T' if side > 0 else 'B'}{i + 1:03d}"
            t = c << gf.components.text(text=name, size=30, layer=LAYER.TEXT)
            t.dmove((px - 40, py + side * (PAD_SIZE / 2 + 15) - (30 if side < 0 else 0)))   # outer side of the pad
            pins.append(dict(pad=name, pad_x=round(px, 1), pad_y=py,
                             column=d["col"] + 1, mode=d["row"] + 1, heater=d["kind"],
                             terminal="left" if d["lead"] == "e1" else "right"))
    return pins


def _walk(c: gf.Component, port: gf.Port, steps: list) -> tuple[gf.Port, float]:
    """Continue from `port`: ("S", L), ("L", R) / ("R", R) Euler 90-degree bends of footprint R,
    ("F", dy, L) S-bend shifting dy to the left of the direction of travel. Returns the end
    port and the path length added."""
    length = 0.0
    for st in steps:
        if st[0] == "S":
            if st[1] <= 1e-9:
                continue
            r = c << _straight(st[1])
            r.connect("o1", port, allow_type_mismatch=True)
            length += st[1]
        elif st[0] in "LR":
            comp = bend_euler(radius=st[1])
            r = c << comp
            r.connect("o1", port, allow_type_mismatch=True, mirror=(st[0] == "R"))
            length += float(comp.info["length"])
        else:
            if abs(st[1]) < 1e-9:
                comp = _straight(st[2])
                length += st[2]
            else:
                comp = bend_s(dy=st[1], length=st[2])
                length += float(comp.info["path_length"])
            r = c << comp
            r.connect("o1", port, allow_type_mismatch=True)
        port = r.ports["o2"]
    return port, length


def _port(x: float, y: float, heading: float) -> gf.Port:
    """A port that a waveguide leaving (x, y) with the given heading (deg) connects to."""
    return gf.Port("p", center=(x, y), width=C["wg_width"], orientation=heading, layer=LAYER.WG)


# ----------------------------------------------------------------------------- bands
def band(cols: range, first_col_without_phi: bool) -> tuple[gf.Component, list[dict], float]:
    """One band of columns in local coordinates: heading +x from x = 0, mode i at y = (i - 5.5) P.
    Returns the band, its heater leads (local coordinates) and its length."""
    b = gf.Component()
    dc, ps = directional_coupler(), phase_shifter()
    l_dc, l_ps = dc.ports["o3"].dcenter[0], ps.ports["o2"].dcenter[0]
    l_col = l_ps + 2 * l_dc + l_ps
    y = lambda i: (i - (N - 1) / 2) * P          # noqa: E731
    leads = []
    for k, col in enumerate(cols):
        x = k * l_col
        pairs = [(i, i + 1) for i in range(col % 2, N - 1, 2)]
        paired = {m for pr in pairs for m in pr}
        for a, bb in pairs:
            elements = [(0.0, "phi"), (l_ps + l_dc, "theta")]
            for xo, kind in elements:
                if kind == "phi" and first_col_without_phi and k == 0:
                    for m in (a, bb):
                        s = b << _straight(l_ps)
                        s.dmove((x + xo, y(m)))
                    continue
                h = b << ps
                h.dmove((x + xo, y(bb)))
                s = b << _straight(l_ps)
                s.dmove((x + xo, y(a)))
                for e in ("e1", "e2"):
                    leads.append(dict(col=col, row=bb, kind=kind, lead=e, x=h.ports[e].dcenter[0], y=y(bb)))
            for xo in (l_ps, 2 * l_ps + l_dc):
                r = b << dc
                r.dmove((x + xo, y(a) + P / 2))
        for m in set(range(N)) - paired:
            s = b << _straight(l_col)
            s.dmove((x, y(m)))
    return b, leads, len(cols) * l_col


# ----------------------------------------------------------------------------- fold
def fold_steps(i: int) -> list:
    """Route of mode i from the lower band's end (heading +x) to the upper band's end (heading -x)."""
    xa = RB + (N - 1 - i) * P                    # turn 1: verticals, mode 11 innermost (left)
    xb = RB + (N - 1) / 2 * P + ((N - 1) / 2 - i) * Q   # after the fan: pitch Q
    return [
        ("L", RB + (N - 1 - i) * P),             # left, pitch P (mode 11 inner)
        ("F", -(xb - xa), L_FAN),                # fan 20 -> 60 um (heading +y: left = -x)
        ("R", RB + i * Q),                       # right, pitch Q (mode 0 inner)
        ("F", ((i - (N - 1) / 2) * P) - (i * Q - (N - 1) / 2 * Q) - 0.0, L_FAN),  # fan 60 -> 20 um
        ("L", RB + (N - 1 - i) * P),             # left, pitch P (mode 11 inner)
        ("S", S_RISE),
        ("L", RB + (N - 1 - i) * P),             # left, pitch P: now heading -x, mode 0 on top
    ]


# ----------------------------------------------------------------------------- chip
@gf.cell
def mesh12_folded() -> gf.Component:
    c = gf.Component()
    lower, leads_lo, l_band = band(range(0, 6), first_col_without_phi=True)
    upper, leads_up, _ = band(range(6, 12), first_col_without_phi=False)

    # lower band and its end straight, then the fold, mode by mode
    rl = c << lower
    rl.dmove((X0, Y_L))
    x_r = X0 + l_band
    fold_len = []
    ends = []
    for i in range(N):
        y_i = Y_L + (i - (N - 1) / 2) * P
        s = c << _straight(S_END)
        s.dmove((x_r, y_i))
        end, L = _walk(c, _port(x_r + S_END, y_i, 0), fold_steps(i))
        fold_len.append(L)
        ends.append(end)
    x3 = ends[0].dcenter[0]
    y_u_rows = sorted(e.dcenter[1] for e in ends)
    y_u = (y_u_rows[0] + y_u_rows[-1]) / 2
    for i, e in enumerate(ends):
        if abs(e.dcenter[0] - x3) > 1e-3 or abs(e.dcenter[1] - (y_u - (i - (N - 1) / 2) * P)) > 1e-3:
            raise RuntimeError(f"fold end of mode {i} misplaced: {e.dcenter}")

    # upper band: the local band rotated by 180 deg, its local start at the fold side
    x_ur = x3 - S_END                                       # right end of the upper band
    for i in range(N):
        s = c << _straight(S_END)
        s.drotate(180)
        s.dmove((x3, y_u - (i - (N - 1) / 2) * P))
    ru = c << upper
    ru.drotate(180)
    ru.dmove((x_ur, y_u))
    x_ul = x_ur - l_band                                    # left end of the upper band

    # facets: inputs (lower band) and outputs (upper band) on the left
    ec = edge_coupler()
    l_ec = ec.ports["o2"].dcenter[0]
    io = []
    for i in range(N):
        for y_c, x_band, sgn in ((Y_L, X0, 1), (y_u, x_ul, -1)):
            fy = y_c + sgn * (i - (N - 1) / 2) * FP
            ry = y_c + sgn * (i - (N - 1) / 2) * P
            e = c << ec
            e.dmove((0, fy))
            s = c << _straight(x_band - IO_FAN - l_ec)
            s.dmove((l_ec, fy))
            b = c << bend_s(dy=ry - fy, length=IO_FAN)
            b.dmove((x_band - IO_FAN, fy))
            t = c << gf.components.text(text=str(i + 1), size=40, layer=LAYER.TEXT)
            t.dmove((l_ec + 50, fy + 12))                      # mode number above its fiber waveguide
            io.append(dict(mode=i, port="in" if sgn > 0 else "out", fiber_y=round(fy, 2),
                           fan_length=float(b.cell.info["path_length"]), lead_straight=x_band - IO_FAN - l_ec))

    # electrical: transform leads to chip coordinates, then lanes and pads
    leads = []
    for d in leads_lo:
        leads.append(dict(d, band=0, x=d["x"] + X0, y=d["y"] + Y_L, side=-1))
    for d in leads_up:
        # rotated by 180 deg about the origin, then moved to (x_ur, y_u); local e1 lanes go -x,
        # which becomes +x on the chip, so the lanes are assigned in local coordinates first
        leads.append(dict(d, band=1, side=-1))
    lo = [d for d in leads if d["band"] == 0]
    up = [d for d in leads if d["band"] == 1]
    assign_lanes(lo)
    assign_lanes(up)                                        # local frame: wires go local-down
    for d in up:
        d["x"], d["y"], d["lane_x"] = x_ur - d["x"], y_u - d["y"], x_ur - d["lane_x"]
        d["side"] = 1
    pins = route(c, lo, x_center=CHIP_L / 2, pad_y=CHIP_W / 2 - 250 + Y_L, y0=Y_L, prefix="")
    pins += route(c, up, x_center=CHIP_L / 2, pad_y=CHIP_W / 2 - 250 - y_u, y0=y_u, prefix="")

    c.add_polygon([(0, -CHIP_W / 2), (CHIP_L, -CHIP_W / 2), (CHIP_L, CHIP_W / 2), (0, CHIP_W / 2)],
                  layer=LAYER.FLOORPLAN)
    c.add_polygon([(-0.5, -CHIP_W / 2), (0.5, -CHIP_W / 2), (0.5, CHIP_W / 2), (-0.5, CHIP_W / 2)], layer=LAYER.FACET)
    for txt, xy, size in (("SIN_DEMO folded 12-mode Clements mesh  928 nm", (2500, -75), 150),
                          ("IN 1-12", (150, Y_L - 950), 60), ("OUT 1-12", (150, y_u + 850), 60)):
        t = c << gf.components.text(text=txt, size=size, layer=LAYER.TEXT)
        t.dmove(xy)
    for k, v in dict(pins=len(pins), heaters=len(leads) // 2, x_fold_end=round(x3 + RB + (N - 1) * P, 1),
                     band_length=round(l_band, 1), y_upper=round(y_u, 1)).items():
        c.info[k] = v
    _write(pins, fold_len, io)
    return c


def _write(pins, fold_len, io) -> None:
    OUT.mkdir(exist_ok=True)
    with open(OUT / "sin_mesh12_folded_pinmap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pins[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(pins)
    ref = max(fold_len)
    with open(OUT / "sin_mesh12_folded_delays.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["mode", "fold_length_um", "fold_short_of_longest_um", "fold_delay_spread_ps",
                    "in_fan_length_um", "out_fan_length_um"])
        fans = {(d["mode"], d["port"]): d["fan_length"] for d in io}
        for i, L in enumerate(fold_len):
            w.writerow([i + 1, round(L, 3), round(ref - L, 3), round((ref - L) * 1e-6 * NG / 3e8 * 1e12, 4),
                        round(fans[(i, "in")], 3), round(fans[(i, "out")], 3)])


if __name__ == "__main__":
    chip = mesh12_folded()
    path = chip.write_gds(OUT / "sin_mesh12_folded.gds")
    print("wrote", path, "|", dict(chip.info))