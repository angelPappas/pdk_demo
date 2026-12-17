"""Colors and visibility for the GDS layers in the SiN PDK."""

from gdsfactory.technology import LayerView, LayerViews

from .layers import LAYER

_COLORS = {
    "WG": "#7F77DD",
    "WG_TOP_REMOVE": "#D4537E",
    "HEATER": "#378ADD",
    "METAL": "#BA7517",
    "PAD_OPEN": "#FAC775",
    "DEEP_TRENCH": "#5F5E5A",
    "FACET": "#E24B4A",
    "WG_NARROW": "#B4B2A9",
    "TEXT": "#444441",
    "FLOORPLAN": "#888780",
}

# Keyed by layer name (strings), which avoids pydantic serialization warnings.
LAYER_VIEWS = LayerViews(
    layer_views={
        name: LayerView(layer=getattr(LAYER, name), color=color, name=name)
        for name, color in _COLORS.items()
    }
)
