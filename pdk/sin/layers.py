"""Which GDS layers exist in the SiN demo PDK.

Platform: symmetric double-stripe SiN waveguide in SiO2 (TriPleX-like), as in the
12-mode QuiX processor at 940 nm (de Goede et al. 2022). Both stripes are patterned
together, so one waveguide layer draws the whole optical circuit.
"""

from gdsfactory.technology import LayerMap
from gdsfactory.typings import Layer


class LAYER(LayerMap):
    """LayerMap for the SiN double-stripe demo PDK."""

    # ----------------------------------------------------------------
    # Optical waveguide layers
    # ----------------------------------------------------------------
    WG: Layer = (1, 0)
    """Waveguide layer.

    Defines both SiN stripes of the double-stripe waveguide (patterned together)."""

    WG_TOP_REMOVE: Layer = (2, 0)
    """Upper-stripe removal.

    Where drawn, the upper SiN stripe is removed and only the lower stripe stays.
    Used by the spot-size converter at the chip facet: tapering the upper stripe away
    grows the mode towards the fibre mode. Needs its own mask step."""

    # ----------------------------------------------------------------
    # Thermo-optic phase shifters and electrical routing
    # ----------------------------------------------------------------
    HEATER: Layer = (10, 0)
    """Resistive heater metal on top of the upper cladding.

    Sits above a waveguide; its height above the core is set by the top cladding
    thickness (see constants.csv)."""

    METAL: Layer = (11, 0)
    """Low-resistance routing metal.

    Connects heaters to bond pads. Where METAL overlaps HEATER, the two are in
    electrical contact (no separate via layer)."""

    PAD_OPEN: Layer = (12, 0)
    """Passivation opening over bond pads, for wire bonding or probing."""

    # ----------------------------------------------------------------
    # Thermal isolation and chip definition
    # ----------------------------------------------------------------
    DEEP_TRENCH: Layer = (20, 0)
    """Deep etch through the oxide next to heaters.

    Optional thermal isolation trenches that reduce crosstalk and power per pi."""

    FACET: Layer = (21, 0)
    """Chip facet / dicing line.

    Marks where the chip is diced or etched to expose the edge-coupler facets."""

    # ----------------------------------------------------------------
    # Non-fabrication / documentation layers
    # ----------------------------------------------------------------
    TEXT: Layer = (100, 0)
    """Text and annotation layer. Not intended for fabrication."""

    PORT: Layer = (101, 0)
    """Optical port marker layer. Not intended for fabrication."""

    PORT_ELECTRICAL: Layer = (102, 0)
    """Electrical port marker layer. Not intended for fabrication."""

    DEVREC: Layer = (103, 0)
    """Device recognition layer (device boundaries). Not intended for fabrication."""

    WG_NARROW: Layer = (105, 0)
    """Marks where waveguides may be narrower than the normal minimum width (tapers to
    edge-coupler tips). Inside it the DRC uses drc_wg_min_width_taper. Not fabricated."""

    FLOORPLAN: Layer = (104, 0)
    """Chip floorplan layer (chip boundary, regions). Not intended for fabrication."""
