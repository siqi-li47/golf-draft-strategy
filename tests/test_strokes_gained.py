"""Tests for strokes gained, using made-up holes with known expected strokes."""

import pandas as pd
import pytest

from src.clean import HOLE_KEY, clean
from codes import FAIRWAY, GREEN, HOLED, ROUGH, TEE, WATER, with_groups
from src.par import infer_par
from src.strokes_gained import strokes_gained
from test_clean import row

YD = 36  # Inches per yard


def hole(hole_no, player, putts, par_length=400):
    """Tee to the fairway at 150 yards, onto the green at 10 yards, then putts."""
    rows = [
        row(hole_no, 1, TEE, FAIRWAY, par_length * YD, 150 * YD),
        row(hole_no, 2, FAIRWAY, GREEN, 150 * YD, 10 * YD),
    ]
    if putts == 1:
        rows.append(row(hole_no, 3, GREEN, HOLED, 10 * YD, 0))
    else:
        rows += [row(hole_no, 3, GREEN, GREEN, 10 * YD, 1 * YD),
                 row(hole_no, 4, GREEN, HOLED, 1 * YD, 0)]
    return [r | {"player_id": player} for r in rows]


@pytest.fixture
def data():
    """Two players on the same 10 holes: p1 always one-putts, p2 always two-putts."""
    rows = []
    for h in range(1, 11):
        rows += hole(h, "p1", putts=1) + hole(h, "p2", putts=2)
    holes, shots, _ = clean(pd.DataFrame(rows))
    return holes, with_groups(shots)


def sg_of(holes, shots, min_shots=1):
    return strokes_gained(shots, infer_par(holes, shots), min_shots=min_shots)


def test_each_holes_strokes_gained_add_up_to_expected_minus_score(data):
    holes, shots = data
    sg = sg_of(holes, shots)
    per_hole = sg.groupby(HOLE_KEY).agg(total=("sg", "sum"), tee=("expected_before", "first"))
    scores = holes.set_index(HOLE_KEY)["score"]
    assert ((per_hole["total"] - (per_hole["tee"] - scores)).abs() < 1e-9).all()


def test_strokes_gained_average_zero_over_the_field(data):
    sg = sg_of(*data)
    assert abs(sg["sg"].sum()) < 1e-9


def test_better_putter_gains_on_the_green(data):
    sg = sg_of(*data)
    putting = sg[sg["area"] == "putting"].groupby("player_id")["sg"].sum()
    assert putting["p1"] > 0 > putting["p2"]
    # From 10 yards, expected strokes is 1.5: p1 gains 0.5 a hole, p2 loses 0.5
    assert putting["p1"] == pytest.approx(5.0)


def test_penalty_strokes_count_against_the_shot_that_caused_them():
    rows = [
        row(1, 1, TEE, WATER, 400 * YD, 150 * YD),
        row(1, 2, None, FAIRWAY, None, 150 * YD, penalty="Strokes"),
        row(1, 3, FAIRWAY, GREEN, 150 * YD, 10 * YD),
        row(1, 4, GREEN, HOLED, 10 * YD, 0),
    ]
    holes, shots, _ = clean(pd.DataFrame(rows))
    shots = with_groups(shots)
    sg = sg_of(holes, shots)
    assert sg["strokes_used"].tolist() == [2, 1, 1]


def test_game_areas_follow_the_usual_definitions():
    rows = hole(1, "p1", putts=1, par_length=400)  # A par 4
    rows += [row(2, 1, TEE, GREEN, 170 * YD, 5 * YD), row(2, 2, GREEN, HOLED, 5 * YD, 0)]
    rows += [row(3, 1, TEE, ROUGH, 400 * YD, 50 * YD), row(3, 2, ROUGH, GREEN, 50 * YD, 2 * YD),
             row(3, 3, GREEN, HOLED, 2 * YD, 0)]
    holes, shots, _ = clean(pd.DataFrame(rows))
    shots = with_groups(shots)
    sg = sg_of(holes, shots).set_index(["hole_no", "shot_no"])["area"]
    assert sg[(1, 1)] == "off_the_tee"
    assert sg[(1, 2)] == "approach"  # 150 yards out
    assert sg[(2, 1)] == "approach"  # Tee shot on a par 3
    assert sg[(3, 2)] == "around_the_green"  # 50 yards, from the rough
    assert sg[(1, 3)] == "putting"


def test_suspect_tee_shots_get_no_strokes_gained(data):
    holes, shots = data
    shots.loc[(shots["hole_no"] == 1) & (shots["shot_no"] == 1), "suspect_length"] = True
    sg = sg_of(holes, shots)
    tee_1 = sg[(sg["hole_no"] == 1) & (sg["shot_no"] == 1)]
    assert tee_1["sg"].isna().all()
    assert sg.loc[sg["hole_no"] != 1, "sg"].notna().all()
