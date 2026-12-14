"""Deterministic item-to-field rules, separate from image predictions.

Options are seller inputs, not assertions about what is visible. Only the
clothing color, pattern and neckline and experimental appliance color have model heads.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    choices: tuple[str, ...]
    model_head: str | None = None
    experimental: bool = False


COLORS = ("black", "white", "blue", "grey", "silver", "brown", "beige", "green", "red", "yellow", "orange", "pink", "purple", "multicolor")
COLOR = Field("color", "Color", COLORS)
CLOTHING_COLOR = Field("color", "Color", COLORS, "color")
APPLIANCE_COLOR = Field("color", "Color", COLORS, "color", True)
NECKLINE = Field("neckline", "Neckline", ("collared", "turtleneck", "v-neck", "crew neck"), "neckline", True)
PATTERN = Field("pattern", "Pattern", ("plain", "striped", "floral", "checkered", "dots", "animal", "geometric"), "pattern")
FINISH = Field("finish", "Finish", ("matte", "glossy", "brushed", "metallic"))
MATERIAL = Field("material", "Apparent material", ("metal", "glass", "ceramic", "plastic", "wood"))
HANDLE = Field("handle", "Handle", ("visible", "not visible"))
LID = Field("lid", "Lid", ("visible", "not visible"))
CLOTHING = (CLOTHING_COLOR, PATTERN, Field("size", "Size (seller-provided)", ("XS", "S", "M", "L", "XL", "XXL")))
RULES = {
    "shirt": CLOTHING + (NECKLINE, Field("sleeves", "Sleeve length", ("short sleeve", "long sleeve", "sleeveless"))),
    "t-shirt": CLOTHING + (NECKLINE, Field("sleeves", "Sleeve length", ("short sleeve", "long sleeve", "sleeveless"))),
    "jacket": CLOTHING + (NECKLINE, Field("closure", "Closure", ("zip", "buttons", "open front"))),
    "dress": CLOTHING + (NECKLINE, Field("sleeves", "Sleeve length", ("short sleeve", "long sleeve", "sleeveless"))),
    "jeans": CLOTHING,
    "trousers": CLOTHING,
    "refrigerator": (APPLIANCE_COLOR, FINISH, Field("doors", "Door arrangement", ("single door", "double door", "side-by-side", "French door")), Field("dispenser", "Water or ice dispenser", ("visible", "not visible"))),
    "microwave": (APPLIANCE_COLOR, FINISH, HANDLE, Field("controls", "Controls", ("buttons", "touch panel", "knobs"))),
    "washing machine": (APPLIANCE_COLOR, FINISH, Field("load", "Loading configuration", ("front load", "top load")), Field("controls", "Controls", ("buttons", "touch panel", "knobs"))),
    "range / stove": (COLOR, FINISH, Field("cooktop", "Cooktop type", ("gas", "electric coil", "electric smooth top", "induction")), Field("burners", "Number of burners / zones", ("2", "4", "5", "6")), Field("controls", "Controls", ("knobs", "buttons", "touch panel"))),
    "blender": (COLOR, MATERIAL, HANDLE, LID, Field("controls", "Controls", ("buttons", "dial", "switch", "touch panel"))),
    "pan": (COLOR, MATERIAL, HANDLE, LID),
    "drinking cup": (COLOR, MATERIAL, HANDLE),
    "bowl": (COLOR, MATERIAL),
    "plate": (COLOR, MATERIAL),
}
# Unknown types still get a seller-entered color; no unsupported AI suggestions.
DEFAULT_FIELDS = (COLOR,)


def fields_for(item_type: str | None) -> tuple[Field, ...]:
    if not item_type or not item_type.strip():
        return ()
    return RULES.get(item_type.strip().lower(), DEFAULT_FIELDS)


def field_choices(field: Field, predictions: dict[str, list[str]]) -> tuple[list[str], bool]:
    """Put supported model suggestions first, followed by manual choices."""
    suggested = predictions.get(field.model_head, []) if field.model_head else []
    return list(dict.fromkeys([*suggested, *field.choices])), bool(suggested)
