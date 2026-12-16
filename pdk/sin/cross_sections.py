import gdsfactory as gf

from .constants import CONSTANTS
from .layers import LAYER


def wg(
    width: float = CONSTANTS["wg_width"],
    radius: float = CONSTANTS["wg_radius"],
    radius_min: float = CONSTANTS["wg_radius_min"],
) -> gf.CrossSection:
    """Double-stripe SiN waveguide (both stripes drawn on WG).

    radius is the footprint of the Euler bends used in routing; radius_min is the smallest
    local radius allowed (an Euler bend is tighter in its middle than its footprint).
    """
    return gf.cross_section.cross_section(
        width=width,
        layer=LAYER.WG,
        radius=radius,
        radius_min=radius_min,
    )


def metal_routing(
    width: float = CONSTANTS["metal_route_width"],
) -> gf.CrossSection:
    """Electrical routing on METAL (heaters to bond pads)."""
    return gf.cross_section.cross_section(
        width=width,
        layer=LAYER.METAL,
        port_names=("e1", "e2"),
        port_types=("electrical", "electrical"),
    )
