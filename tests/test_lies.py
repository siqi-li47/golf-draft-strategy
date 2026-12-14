"""Tests for decoding the lie codes, using made-up holes with codes whose meaning we know."""

import pandas as pd
import pytest

from src.clean import clean
from src.lies import add_lie_groups, club_table, decode_lies, location_table, next_event_table
from test_clean import row

TEE, FAIRWAY, ROUGH, GREEN, HOLED = "LIE_1", "LIE_2", "LIE_3", "LIE_4", "LIE_5"
WATER, OUT_OF_BOUNDS, FRINGE, BUNKER, TREES = "LIE_6", "LIE_7", "LIE_8", "LIE_9", "LIE_10"
YD = 36  # Inches per yard
FAIRWAY_HOLES = 40


def fairway_hole(hole):
    """Tee shot to the fairway 125 yards out, onto the green, then one putt: 2 strokes left."""
    return [
        row(hole, 1, TEE, FAIRWAY, 400 * YD, 125 * YD),
        row(hole, 2, FAIRWAY, GREEN, 125 * YD, 10 * YD),
        row(hole, 3, GREEN, HOLED, 10 * YD, 0),
    ]


def rough_hole(hole, extra_putt):
    """Tee shot to the rough 125 yards out; on the green, one or two putts."""
    rows = [row(hole, 1, TEE, ROUGH, 400 * YD, 125 * YD),
            row(hole, 2, ROUGH, GREEN, 125 * YD, 10 * YD)]
    if extra_putt:
        return rows + [row(hole, 3, GREEN, GREEN, 10 * YD, 1 * YD), row(hole, 4, GREEN, HOLED, 1 * YD, 0)]
    return rows + [row(hole, 3, GREEN, HOLED, 10 * YD, 0)]


def short_rough_hole(hole):
    """Approach into the rough beside the green, so rough is sometimes close to the hole."""
    return [
        row(hole, 1, TEE, FAIRWAY, 400 * YD, 90 * YD),
        row(hole, 2, FAIRWAY, ROUGH, 90 * YD, 30 * YD),
        row(hole, 3, ROUGH, GREEN, 30 * YD, 2 * YD),
        row(hole, 4, GREEN, HOLED, 2 * YD, 0),
    ]


def trees_hole(hole):
    """Into the trees 125 yards out: a chip back to the fairway first."""
    return [
        row(hole, 1, TEE, TREES, 400 * YD, 125 * YD),
        row(hole, 2, TREES, FAIRWAY, 125 * YD, 90 * YD),
        row(hole, 3, FAIRWAY, GREEN, 90 * YD, 5 * YD),
        row(hole, 4, GREEN, GREEN, 5 * YD, 1 * YD),
        row(hole, 5, GREEN, HOLED, 1 * YD, 0),
    ]


def short_game_hole(hole, lie):
    """Approach from 90 yards missing the green into `lie`, 15 yards out, then up and down."""
    return [
        row(hole, 1, TEE, FAIRWAY, 400 * YD, 90 * YD),
        row(hole, 2, FAIRWAY, lie, 90 * YD, 15 * YD),
        row(hole, 3, lie, GREEN, 15 * YD, 2 * YD),
        row(hole, 4, GREEN, HOLED, 2 * YD, 0),
    ]


def water_hole(hole):
    """Tee shot into water, a penalty and a drop in the fairway nearby."""
    return [
        row(hole, 1, TEE, WATER, 400 * YD, 120 * YD),
        row(hole, 2, None, FAIRWAY, None, 125 * YD, penalty="penalty_area"),
        row(hole, 3, FAIRWAY, GREEN, 125 * YD, 10 * YD),
        row(hole, 4, GREEN, HOLED, 10 * YD, 0),
    ]


def out_of_bounds_hole(hole):
    """Tee shot out of bounds, a penalty that puts the ball back on the tee, then a re-tee."""
    return [
        row(hole, 1, TEE, OUT_OF_BOUNDS, 400 * YD, 60 * YD),
        row(hole, 2, None, TEE, None, 400 * YD, penalty="stroke_and_distance"),
        row(hole, 3, TEE, FAIRWAY, 400 * YD, 125 * YD),
        row(hole, 4, FAIRWAY, GREEN, 125 * YD, 10 * YD),
        row(hole, 5, GREEN, HOLED, 10 * YD, 0),
    ]


@pytest.fixture(scope="module")
def shots():
    builders = (
        [fairway_hole] * FAIRWAY_HOLES
        + [lambda h: rough_hole(h, extra_putt=False)] * 8 + [lambda h: rough_hole(h, extra_putt=True)] * 2
        + [short_rough_hole] * 10 + [trees_hole] * 5
        + [lambda h: short_game_hole(h, FRINGE)] * 5 + [lambda h: short_game_hole(h, BUNKER)] * 5
        + [water_hole] * 2 + [out_of_bounds_hole] * 2
    )
    rows = [r for hole, build in enumerate(builders, start=1) for r in build(hole)]
    raw = pd.DataFrame(rows)
    raw.loc[raw["shot_no"] == 1, "club"] = "Driver"
    raw.loc[raw["lie_before"] == BUNKER, "club"] = "Wedge"
    raw.loc[raw["lie_before"] == FRINGE, "club"] = "Putter"
    _, shots, _ = clean(raw)
    return shots


@pytest.fixture(scope="module")
def lies(shots):
    return decode_lies(shots)


# Evidence tables

def test_penalty_rows_are_not_counted_as_shots(shots):
    tees = (shots["lie_before"] == TEE) & ~shots["is_penalty"]
    assert location_table(shots).loc[TEE, "shots"] == tees.sum()


def test_club_shares_use_only_shots_with_a_known_club(shots):
    table = club_table(shots)
    assert table.loc[BUNKER, "Wedge"] == 100
    assert GREEN not in table.index


def test_next_event_separates_a_drop_from_a_replay(shots):
    table = next_event_table(shots)
    assert table.loc[WATER, ["penalty_next_pct", "replay_pct"]].tolist() == [100, 0]
    assert table.loc[OUT_OF_BOUNDS, ["penalty_next_pct", "replay_pct"]].tolist() == [100, 100]


# Decoding

@pytest.mark.parametrize("code, group", [
    (HOLED, "holed"), (TEE, "tee"), (GREEN, "green"), (FAIRWAY, "fairway"), (ROUGH, "rough"),
    (TREES, "recovery"), (FRINGE, "fringe"), (BUNKER, "greenside_bunker"),
    (WATER, "penalty_area"), (OUT_OF_BOUNDS, "stroke_and_distance"),
])
def test_every_code_is_decoded(lies, code, group):
    assert lies.loc[code, "group"] == group


def test_every_code_has_evidence_and_a_valid_confidence(lies):
    assert lies["evidence"].str.len().gt(0).all()
    assert set(lies["confidence"]) <= {"high", "medium", "low"}


def test_penalty_codes_are_sure_even_when_rare(lies):
    assert lies.loc[[WATER, OUT_OF_BOUNDS], "confidence"].eq("high").all()


def test_rough_that_is_never_near_the_green_is_a_fairway_bunker():
    rows = [r for h in range(1, FAIRWAY_HOLES + 1) for r in fairway_hole(h)]
    rows += [r for h in range(100, 110) for r in rough_hole(h, extra_putt=h < 102)]
    _, shots, _ = clean(pd.DataFrame(rows))
    assert decode_lies(shots).loc[ROUGH, "group"] == "fairway_bunker"


# Groups

def test_groups_are_added_to_both_ends_of_each_shot(shots, lies):
    first_shot = add_lie_groups(shots, lies).iloc[0]
    assert (first_shot["group_before"], first_shot["group_after"]) == ("tee", "fairway")


def test_penalty_rows_have_no_starting_group(shots, lies):
    grouped = add_lie_groups(shots, lies)
    assert grouped.loc[grouped["is_penalty"], "group_before"].isna().all()


def test_unknown_code_stops_the_run(shots, lies):
    changed = shots.copy()
    changed.loc[changed.index[0], "lie_after"] = "LIE_99"
    with pytest.raises(ValueError, match="LIE_99"):
        add_lie_groups(changed, lies)


def test_input_table_is_not_changed(shots, lies):
    before = shots.copy()
    add_lie_groups(shots, lies)
    pd.testing.assert_frame_equal(shots, before)
