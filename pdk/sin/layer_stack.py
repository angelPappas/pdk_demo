"""Describes the physical structure of the wafer (symmetric double-stripe SiN in SiO2).

All dimensions in micrometers, read from constants.csv. Stripe width, thickness and gap
were chosen in task 5; the oxide thicknesses are still to be fixed by the heater study
(task 17), with the bottom oxide >= box_min_thickness for negligible substrate leakage.

From bottom to top:

    Si substrate
    SiO2 bottom oxide          box_thickness
    SiN lower stripe           sin_thickness
    SiO2 between stripes       sin_gap
    SiN upper stripe           sin_thickness
    SiO2 top cladding          top_cladding_thickness  (heater height above the core)
    heater metal               (material and thickness open, task 17)
    routing metal              (open)
"""

from .constants import CONSTANTS

SIN_STACK = {
    "substrate": {
        "material": "Silicon",
        "thickness": None,
    },
    "box": {
        "material": "SiO2",
        "thickness": CONSTANTS["box_thickness"],
    },
    "sin_bottom": {
        "material": "Si3N4",
        "thickness": CONSTANTS["sin_thickness"],
    },
    "sin_gap": {
        "material": "SiO2",
        "thickness": CONSTANTS["sin_gap"],
    },
    "sin_top": {
        "material": "Si3N4",
        "thickness": CONSTANTS["sin_thickness"],
    },
    "top_cladding": {
        "material": "SiO2",
        "thickness": CONSTANTS["top_cladding_thickness"],
    },
    "heater": {
        "material": None,
        "thickness": None,
    },
    "metal": {
        "material": None,
        "thickness": None,
    },
}


def core_thickness() -> float:
    """Total thickness of the double-stripe core (both stripes plus the oxide between)."""
    return 2 * CONSTANTS["sin_thickness"] + CONSTANTS["sin_gap"]
