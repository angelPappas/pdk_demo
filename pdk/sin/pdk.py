import gdsfactory as gf

from .cells.bend_euler import bend_euler, bend_euler_180
from .cells.bend_s import bend_s
from .cells.directional_coupler import directional_coupler
from .cells.edge_coupler import edge_coupler
from .cells.phase_shifter import bond_pad, phase_shifter
from .cells.straight import straight
from .cross_sections import metal_routing, wg
from .layer_views import LAYER_VIEWS
from .layers import LAYER

# Cells are added here as they are built (tasks 16, 20, 25, 26 to come).
SIN_PDK = gf.Pdk(
    name="SIN_DEMO",
    version="0.1.0",
    layers=LAYER,
    layer_views=LAYER_VIEWS,
    cross_sections={
        "wg": wg,
        "metal_routing": metal_routing,
    },
    cells={
        "straight": straight,
        "bend_euler": bend_euler,
        "bend_euler_180": bend_euler_180,
        "bend_s": bend_s,
        "directional_coupler": directional_coupler,
        "edge_coupler": edge_coupler,
        "phase_shifter": phase_shifter,
        "bond_pad": bond_pad,
    },
)

SIN_PDK.activate()
