"""Strokes gained: how much each shot improved a player's position.

    Expected strokes:  how many strokes the average player in the file needs to
                       finish from a lie group and distance. Fitted per group as
                       the best curve that never goes down as distance grows.
    Strokes gained:    expected before - expected at the next swing - strokes used.

"Strokes used" is 1, plus any penalty strokes before the next swing, so a drive
into water is charged for the penalty too. A holed shot ends at 0 expected strokes.
Tee shots flagged with `suspect_length` get no strokes gained and aren't used
for the baseline, because their starting distance is wrong.

Game areas follow the usual strokes-gained split:
    off_the_tee       tee shots on par 4s and par 5s
    approach          tee shots on par 3s, and other shots from over 100 yards
    around_the_green  shots from within 100 yards, off the green
    putting           shots from the green

Use it from a notebook:

    shots = add_lie_groups(shots, decode_lies(shots))
    sg = strokes_gained(shots, infer_par(holes, shots))
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.clean import HOLE_KEY
from src.par import PHYSICAL_HOLE

MIN_GROUP_SHOTS = 500  # Groups with fewer shots borrow another group's curve
FALLBACK_GROUP = "recovery"  # Played from by a rare group, a ball is usually in trouble
APPROACH_MIN_YARDS = 100


def fit_baseline(swings: pd.DataFrame, min_shots: int = MIN_GROUP_SHOTS) -> dict:
    """Fit expected strokes against distance for each lie group with enough shots."""
    usable = swings[~swings["suspect_length"]]
    baseline = {}
    for group, shots in usable.groupby("group_before"):
        if len(shots) >= min_shots:
            model = IsotonicRegression(increasing=True, out_of_bounds="clip")
            baseline[group] = model.fit(shots["yards_before"], shots["strokes_left"])
    return baseline


def expected_strokes(baseline: dict, groups: pd.Series, yards: pd.Series) -> np.ndarray:
    """Look up expected strokes for each position, using the fallback for rare groups."""
    expected = np.full(len(groups), np.nan)
    for group in groups.dropna().unique():
        rows = (groups == group).to_numpy()
        model = baseline[group] if group in baseline else baseline[FALLBACK_GROUP]
        expected[rows] = model.predict(yards[rows])
    return expected


def game_area(swings: pd.DataFrame) -> np.ndarray:
    """Label each swing with its game area."""
    from_tee = swings["group_before"] == "tee"
    return np.select(
        [
            from_tee & (swings["par"] >= 4),
            from_tee,
            swings["group_before"] == "green",
            swings["yards_before"] > APPROACH_MIN_YARDS,
        ],
        ["off_the_tee", "approach", "putting", "approach"],
        default="around_the_green",
    )


def strokes_gained(shots: pd.DataFrame, pars: pd.DataFrame,
                   min_shots: int = MIN_GROUP_SHOTS) -> pd.DataFrame:
    """Return one row per swing with its expected strokes, strokes gained and game area.

    `shots` must already have lie groups (see `add_lie_groups`).
    """
    shots = shots.merge(pars[PHYSICAL_HOLE + ["par"]], on=PHYSICAL_HOLE)
    swings = shots[~shots["is_penalty"]].sort_values(HOLE_KEY + ["shot_no"], ignore_index=True)

    baseline = fit_baseline(swings, min_shots)
    next_swing = swings.groupby(HOLE_KEY)[["group_before", "yards_before", "shot_no"]].shift(-1)
    is_last = next_swing["shot_no"].isna()

    swings["expected_before"] = expected_strokes(
        baseline, swings["group_before"], swings["yards_before"])
    swings["expected_after"] = np.where(
        is_last, 0.0,
        expected_strokes(baseline, next_swing["group_before"], next_swing["yards_before"]))
    # Strokes until the next swing, so penalty strokes in between count against this one
    swings["strokes_used"] = (next_swing["shot_no"] - swings["shot_no"]).fillna(1)

    swings["sg"] = swings["expected_before"] - swings["expected_after"] - swings["strokes_used"]
    swings.loc[swings["suspect_length"], "sg"] = np.nan
    swings["area"] = game_area(swings)
    return swings
