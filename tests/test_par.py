"""Tests for par inference, using made-up holes."""

import pandas as pd

from src.clean import clean
from codes import FAIRWAY, GREEN, HOLED, TEE, with_groups
from src.par import course_summary, infer_par
from test_clean import row

INCHES_PER_YARD = 36


def played(hole, yards, reach_green_on, score, player="p1", round_no=1):
    """One player's hole: fairway shots, onto the green on a given shot, then putts."""
    start = yards * INCHES_PER_YARD
    position = start
    rows = []
    for shot in range(1, reach_green_on):
        after = start * (reach_green_on - shot) / reach_green_on
        rows.append(row(hole, shot, TEE if shot == 1 else FAIRWAY, FAIRWAY, position, after))
        position = after
    rows.append(row(hole, reach_green_on, TEE if reach_green_on == 1 else FAIRWAY,
                    GREEN, position, 360))
    position = 360
    for shot in range(reach_green_on + 1, score + 1):
        last = shot == score
        rows.append(row(hole, shot, GREEN, HOLED if last else GREEN, position, 0 if last else 36))
        position = 0 if last else 36
    return [r | {"player_id": player, "round_no": round_no} for r in rows]


def par_of(rows):
    holes, shots, _ = clean(pd.DataFrame(rows))
    return infer_par(holes, with_groups(shots)).set_index("hole_no")["par"]


def test_short_hole_is_a_par_3():
    assert par_of(played(1, 180, 1, 3))[1] == 3


def test_par_3_is_found_even_when_the_length_is_wrong():
    # Recorded as 450 yards, but scored and reached like a par 3: two of three votes
    assert par_of(played(1, 450, 1, 3))[1] == 3


def test_short_length_alone_is_not_enough_for_a_par_3():
    # Recorded as 180 yards, but scored and reached like a par 4: one vote
    assert par_of(played(1, 180, 2, 4))[1] == 4


def test_ordinary_hole_is_a_par_4():
    assert par_of(played(1, 420, 2, 4))[1] == 4


def test_long_hard_hole_reached_in_3_is_a_par_5():
    assert par_of(played(1, 560, 3, 5))[1] == 5


def test_length_alone_is_not_enough_for_a_par_5():
    # Long, but scored and reached like a par 4: only one of three votes
    assert par_of(played(1, 520, 2, 4))[1] == 4


def test_two_votes_without_length_make_a_par_5():
    # Short for a par 5, but hard and rarely reached in 2
    assert par_of(played(1, 480, 3, 5))[1] == 5


def test_median_length_is_used_when_tees_move():
    rows = (played(1, 240, 1, 3, round_no=1) + played(1, 240, 1, 3, round_no=2)
            + played(1, 300, 1, 3, round_no=3))
    holes, shots, _ = clean(pd.DataFrame(rows))
    pars = infer_par(holes, with_groups(shots))
    assert pars.loc[0, "yards"] == 240
    assert pars.loc[0, "par"] == 3


def test_scores_are_averaged_over_players():
    rows = played(1, 450, 2, 4, player="p1") + played(1, 450, 3, 5, player="p2")
    holes, shots, _ = clean(pd.DataFrame(rows))
    pars = infer_par(holes, with_groups(shots))
    assert pars.loc[0, "mean_score"] == 4.5
    assert pars.loc[0, "green_in_2"] == 0.5


def test_hole_without_shot_detail_still_gets_a_par():
    # One row holding a score of 5, so there's no green-in-2 signal
    score_only = [row(1, 5, TEE, HOLED, 560 * INCHES_PER_YARD, 0)]
    holes, shots, _ = clean(pd.DataFrame(score_only))
    pars = infer_par(holes, with_groups(shots))
    assert pd.isna(pars.loc[0, "green_in_2"])
    assert pars.loc[0, "par"] == 5


def test_short_hole_without_shot_detail_is_a_par_3():
    # Short and easy is two votes, without needing the green signal
    score_only = [row(1, 3, TEE, HOLED, 180 * INCHES_PER_YARD, 0)]
    holes, shots, _ = clean(pd.DataFrame(score_only))
    assert infer_par(holes, with_groups(shots)).loc[0, "par"] == 3


def test_course_summary_adds_up_the_pars():
    rows = played(1, 180, 1, 3) + played(2, 420, 2, 4) + played(3, 560, 3, 5)
    holes, shots, _ = clean(pd.DataFrame(rows))
    summary = course_summary(infer_par(holes, with_groups(shots))).iloc[0]
    assert summary.tolist() == [3, 12, 1, 1]
