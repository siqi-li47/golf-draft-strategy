"""Infer each hole's par, which the data doesn't give.

A physical hole is one hole on one course at one event. Its par comes from two
votes, each needing at least two of three signals to agree:

    Par 3:  - median length under 260 yards
            - average score under 3.4
            - at least 30% of players reach the green with the tee shot
    Par 5:  - median length of 510 yards or more
            - average score of 4.4 or more
            - under 30% of players reach the green in 2 shots
    Par 4:  everything else.

The cut-offs follow common tour lengths and scoring. Length alone isn't enough:
tees move between rounds, length guides overlap, and a course's recorded
lengths can be wrong (copied from another course, say). Where a hole has no
shot detail, the green signals are missing and count as "no" votes.

Use it from a notebook:

    shots = add_lie_groups(shots, decode_lies(shots))
    pars = infer_par(holes, shots)
    course_summary(pars)
"""

import pandas as pd

from src.clean import HOLE_KEY

# One hole on one course at one event, whoever played it
PHYSICAL_HOLE = ["event_id", "course_no", "hole_no"]

PAR3_MAX_YARDS = 260
PAR3_MAX_SCORE = 3.4
PAR3_MIN_GREEN_IN_1 = 0.3

PAR5_MIN_YARDS = 510
PAR5_MIN_SCORE = 4.4
PAR5_MAX_GREEN_IN_2 = 0.3


def green_shares(shots: pd.DataFrame) -> pd.DataFrame:
    """For each physical hole, the share of players on the green in 1 shot, and in 2 or fewer."""
    on_green = shots[shots["group_after"].isin(["green", "holed"])]
    first = on_green.groupby(HOLE_KEY + ["course_no"], as_index=False)["shot_no"].min()
    first["green_in_1"] = first["shot_no"] == 1
    first["green_in_2"] = first["shot_no"] <= 2
    return first.groupby(PHYSICAL_HOLE)[["green_in_1", "green_in_2"]].mean()


def infer_par(holes: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """Return one row per physical hole, with its signals, votes and inferred par."""
    pars = holes.groupby(PHYSICAL_HOLE).agg(
        yards=("tee_yards", "median"),
        mean_score=("score", "mean"),
        players=("score", "size"),
    )
    pars = pars.join(green_shares(shots))

    pars["par3_votes"] = (
        (pars["yards"] < PAR3_MAX_YARDS).astype(int)
        + (pars["mean_score"] < PAR3_MAX_SCORE).astype(int)
        + (pars["green_in_1"] >= PAR3_MIN_GREEN_IN_1).astype(int)
    )
    pars["par5_votes"] = (
        (pars["yards"] >= PAR5_MIN_YARDS).astype(int)
        + (pars["mean_score"] >= PAR5_MIN_SCORE).astype(int)
        + (pars["green_in_2"] < PAR5_MAX_GREEN_IN_2).astype(int)
    )
    pars["par"] = 4
    pars.loc[pars["par5_votes"] >= 2, "par"] = 5
    pars.loc[pars["par3_votes"] >= 2, "par"] = 3
    return pars.reset_index()


def course_summary(pars: pd.DataFrame) -> pd.DataFrame:
    """Total par and number of par 3s and 5s per course, as a sanity check."""
    by_course = pars.groupby(["event_id", "course_no"])["par"]
    return pd.DataFrame({
        "holes": by_course.size(),
        "total_par": by_course.sum(),
        "par3s": by_course.apply(lambda p: (p == 3).sum()),
        "par5s": by_course.apply(lambda p: (p == 5).sum()),
    })
