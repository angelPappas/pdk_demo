"""Design rules and checks (DRC) of the SiN demo PDK.

Rule values live in constants.csv (single source of truth, rows ``drc_*``). This file does two things:

1. ``write_drc_deck()`` writes ``sin.lydrc``, a KLayout DRC macro that a user runs on any GDS
   (KLayout: Tools > Macros, or ``klayout -b -r sin.lydrc -rd input=chip.gds -rd report=chip.lyrdb``).
2. ``check()`` runs the same width / space rules from Python (klayout.db, installed with gdsfactory),
   so the PDK cells can be checked in a script or in CI without opening KLayout.

The minimum bend radius is not a layout-polygon rule: it stays in the cross-section
(``radius_min`` in cross_sections.py), where gdsfactory checks it when routing.

Run ``python -m pdk.sin.drc`` to write the deck and the KLayout layer properties (sin.lyp), and
check every PDK cell plus one deliberately bad cell.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import gdsfactory as gf
import klayout.db as kdb

from .constants import CONSTANTS
from .layers import LAYER

ANGLE = CONSTANTS["drc_angle_limit"]

# (rule name, layer name, kind, limit in um[, region: "outside"/"inside" WG_NARROW])
RULES = [
    ("WG.W.1", "WG", "width", CONSTANTS["drc_wg_min_width"], "outside"),
    ("WG.W.2", "WG", "width", CONSTANTS["drc_wg_min_width_taper"], "inside"),
    ("WG.S.1", "WG", "space", CONSTANTS["drc_wg_min_space"]),
    ("HEATER.W.1", "HEATER", "width", CONSTANTS["drc_heater_min_width"]),
    ("HEATER.S.1", "HEATER", "space", CONSTANTS["drc_heater_min_space"]),
    ("METAL.W.1", "METAL", "width", CONSTANTS["drc_metal_min_width"]),
    ("METAL.S.1", "METAL", "space", CONSTANTS["drc_metal_min_space"]),
]
# Still to add (task 22): heater-to-waveguide alignment, pad size and PAD_OPEN enclosure.


def write_drc_deck(path: str | Path = "sin.lydrc") -> Path:
    """Write the rules above as a KLayout DRC macro (.lydrc)."""
    lines = ["# SIN_DEMO design rules (values from constants.csv)", 'report("SIN_DEMO DRC", $report)', ""]
    for name in ("WG", "WG_NARROW", "HEATER", "METAL"):
        layer, dtype = getattr(LAYER, name)
        lines.append(f"{name} = input({layer}, {dtype})")
    lines.append("")
    for rule, layer, kind, limit, *where in RULES:
        src = layer
        if where:
            src = f"{layer}.{'not' if where[0] == 'outside' else 'and'}(WG_NARROW)"
        lines.append(
            f'{src}.{kind}({limit}.um, angle_limit({ANGLE:g})).output("{rule}", "{layer} {kind} < {limit} um")'
        )
    script = "\n".join(lines).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n<klayout-macro>\n'
        " <description>SIN_DEMO DRC</description>\n <version/>\n <category>drc</category>\n"
        " <prolog/>\n <epilog/>\n <doc/>\n <autorun>false</autorun>\n <autorun-early>false</autorun-early>\n"
        " <shortcut/>\n <show-in-menu>true</show-in-menu>\n <group-name>drc_scripts</group-name>\n"
        " <menu-path>tools_menu.drc.end</menu-path>\n <interpreter>dsl</interpreter>\n"
        " <dsl-interpreter-name>drc-dsl-xml</dsl-interpreter-name>\n"
        f" <text>{script}\n</text>\n</klayout-macro>\n"
    )
    path = Path(path)
    path.write_text(xml)
    return path


def check(component: gf.Component) -> dict[str, int]:
    """Run the rules on a component; returns {rule name: number of violations}."""
    with tempfile.TemporaryDirectory() as tmp:
        gds = Path(tmp) / "c.gds"
        component.write_gds(gds)
        ly = kdb.Layout()
        ly.read(str(gds))
    top = ly.top_cell()
    dbu = ly.dbu
    result = {}
    ln = ly.find_layer(*LAYER.WG_NARROW)
    narrow = kdb.Region(top.begin_shapes_rec(ln)) if ln is not None else kdb.Region()
    for rule, layer, kind, limit, *where in RULES:
        li = ly.find_layer(*getattr(LAYER, layer))
        if li is None:
            result[rule] = 0
            continue
        region = kdb.Region(top.begin_shapes_rec(li))
        region.merge()
        if where:
            region = region - narrow if where[0] == "outside" else region & narrow
        d = round(limit / dbu)
        fn = region.width_check if kind == "width" else region.space_check
        result[rule] = fn(d, False, kdb.Region.Projection, ANGLE).count()
    return result


if __name__ == "__main__":
    from . import pdk  # noqa: F401  (activates the PDK)
    from .cross_sections import metal_routing, wg

    print("wrote", write_drc_deck(Path(__file__).with_name("sin.lydrc")))
    from .layer_views import LAYER_VIEWS

    lyp = Path(__file__).with_name("sin.lyp")
    LAYER_VIEWS.to_lyp(lyp)
    print("wrote", lyp, "(KLayout layer colours: File > Load Layer Properties, or klayout -l sin.lyp)")
    from .cells.bend_euler import bend_euler, bend_euler_180
    from .cells.bend_s import bend_s
    from .cells.directional_coupler import directional_coupler
    from .cells.edge_coupler import edge_coupler
    from .cells.phase_shifter import bond_pad, phase_shifter
    from .cells.straight import straight

    cells = {
        "straight": straight(),
        "bend_euler": bend_euler(),
        "bend_euler_180": bend_euler_180(),
        "bend_s": bend_s(),
        "directional_coupler": directional_coupler(),
        "edge_coupler": edge_coupler(),
        "phase_shifter": phase_shifter(),
        "bond_pad": bond_pad(),
        "metal route": gf.components.straight(length=200, cross_section=metal_routing()),
        "BAD: 0.5 um wg": gf.components.straight(length=200, cross_section=wg(width=0.5)),
        "BAD: 2 um metal": gf.components.straight(length=200, cross_section=metal_routing(width=2)),
    }
    for name, c in cells.items():
        res = check(c)
        print(f"{name:20s}", "clean" if not any(res.values()) else {k: v for k, v in res.items() if v})
