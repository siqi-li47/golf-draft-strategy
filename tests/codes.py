"""Lie codes for the made-up holes in the tests, with their groups already known.

The lie decoding has its own tests; the other steps take the decoded groups as
given, so their tests use this table instead of decoding small samples.
"""

import pandas as pd

from src.lies import add_lie_groups

TEE, FAIRWAY, ROUGH, GREEN, HOLED = "LIE_1", "LIE_2", "LIE_3", "LIE_4", "LIE_5"
WATER, OUT_OF_BOUNDS = "LIE_6", "LIE_7"

KNOWN_LIES = pd.DataFrame({"group": {
    TEE: "tee", FAIRWAY: "fairway", ROUGH: "rough", GREEN: "green", HOLED: "holed",
    WATER: "penalty_area", OUT_OF_BOUNDS: "stroke_and_distance",
}})


def with_groups(shots: pd.DataFrame) -> pd.DataFrame:
    return add_lie_groups(shots, KNOWN_LIES)
