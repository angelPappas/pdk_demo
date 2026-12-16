import gdsfactory as gf

from .cross_sections import metal_routing, wg
from .layer_views import LAYER_VIEWS
from .layers import LAYER

# Cells are added here as they are built (tasks 9, 16, 20, 25, 26).
SIN_PDK = gf.Pdk(
    name="SIN_DEMO",
    version="0.1.0",
    layers=LAYER,
    layer_views=LAYER_VIEWS,
    cross_sections={
        "wg": wg,
        "metal_routing": metal_routing,
    },
    cells={},
)

SIN_PDK.activate()
