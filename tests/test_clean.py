"""Tests for the cleaning, using a made-up round.

The lie codes here are invented on purpose ("TEE", "MID", "END"), which shows the
cleaning doesn't depend on what the codes mean.
"""

import pandas as pd
import pytest

from src.clean import clean


def row(hole, shot_no, before, after, d_before, d_after, penalty=None):
    """Build one raw row. A penalty row has no shot, so no distance travelled."""
    travelled = None if penalty else d_before - d_after
    return {
        "event_id": "e1", "player_id": "p1", "round_no": 1, "course_no": 1,
        "hole_no": hole, "shot_no": shot_no, "shot_index": 0, "year": 2023,
        "draft_seed": 1, "lie_before": before, "lie_after": after,
        "distance_before_inch": d_before, "distance_after_inch": d_after,
        "distance": travelled, "penalty_type": penalty, "club": None,
    }


def normal_hole(hole):
    """A hole played in 3, starting 400 yards away."""
    return [
        row(hole, 1, "TEE", "MID", 14400, 3600),
        row(hole, 2, "MID", "NEAR", 3600, 360),
        row(hole, 3, "NEAR", "END", 360, 0),
    ]


@pytest.fixture
def raw():
    """An 18-hole round, with one example of each problem on holes 2 to 5."""
    rows = normal_hole(1) + [
        # Hole 2: one row holding a score of 4, with no shot detail
        row(2, 4, "TEE", "END", 14400, 0),
        # Hole 3: shot 2 is missing, so a score of 3 has only two rows
        row(3, 1, "TEE", "NEAR", 7200, 360),
        row(3, 3, "NEAR", "END", 360, 0),
        # Hole 4: a penalty stroke after the tee shot
        row(4, 1, "TEE", "MID", 14400, 3600),
        row(4, 2, None, "MID", None, 3600, penalty="Strokes"),
        row(4, 3, "MID", "NEAR", 3600, 360),
        row(4, 4, "NEAR", "END", 360, 0),
        # Hole 5: the final shot has a small leftover distance
        row(5, 1, "TEE", "NEAR", 14400, 360),
        row(5, 2, "NEAR", "END", 360, 12),
    ]
    for hole in range(6, 19):
        rows += normal_hole(hole)
    return pd.DataFrame(rows)


def report_counts(raw):
    _, _, report = clean(raw)
    return report.set_index("item")["count"]


# The cleaning

def test_every_hole_keeps_its_score(raw):
    holes, _, _ = clean(raw)
    scores = holes.set_index("hole_no")["score"]
    assert len(scores) == 18
    assert scores[[1, 2, 3, 4, 5]].tolist() == [3, 4, 3, 4, 2]


def test_only_holes_with_all_their_shots_are_in_shots(raw):
    holes, shots, _ = clean(raw)
    incomplete = set(holes.loc[~holes["has_all_shots"], "hole_no"])
    assert incomplete == {2, 3}
    assert not incomplete & set(shots["hole_no"])


def test_hole_with_a_repeated_row_is_left_out(raw):
    _, shots, _ = clean(pd.concat([raw, raw.iloc[[0]]]))
    assert 1 not in set(shots["hole_no"])


def test_real_hole_in_one_is_kept():
    holes, shots, _ = clean(pd.DataFrame([row(1, 1, "TEE", "END", 5400, 0)]))
    assert holes["has_all_shots"].iloc[0]
    assert len(shots) == 1


def test_rows_are_put_in_shot_order(raw):
    _, shots, _ = clean(raw.sample(frac=1, random_state=1))
    assert shots[shots["hole_no"] == 4]["shot_no"].tolist() == [1, 2, 3, 4]


def test_penalty_row_is_flagged_and_counts_as_a_stroke(raw):
    _, shots, _ = clean(raw)
    hole = shots[shots["hole_no"] == 4]
    assert hole["is_penalty"].tolist() == [False, True, False, False]
    assert hole["strokes_left"].tolist() == [4, 3, 2, 1]


def test_penalty_with_a_recorded_lie_is_still_flagged(raw):
    raw.loc[raw["penalty_type"].notna(), "lie_before"] = "MID"
    _, shots, _ = clean(raw)
    assert shots["is_penalty"].sum() == 1


def test_final_shot_finishes_at_zero(raw):
    _, shots, _ = clean(raw)
    assert (shots.loc[shots["strokes_left"] == 1, "yards_after"] == 0).all()


def test_distances_are_converted_to_yards(raw):
    holes, shots, _ = clean(raw)
    assert shots["yards_before"].iloc[0] == 400
    assert shots["yards_after"].iloc[0] == 100
    assert holes["tee_yards"].iloc[0] == 400
    assert not shots.columns.str.endswith("_inch").any()
    assert "distance" not in shots.columns  # Unused, so dropped


def test_blanks_are_not_filled_in(raw):
    raw.loc[0, "distance_after_inch"] = None
    _, shots, _ = clean(raw)
    assert pd.isna(shots["yards_after"].iloc[0])
    assert shots["club"].isna().all()


def test_input_table_is_not_changed(raw):
    before = raw.copy()
    clean(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_shot_rows_add_up_to_the_scores(raw):
    holes, shots, _ = clean(raw)
    assert len(shots) == holes.loc[holes["has_all_shots"], "score"].sum()


# The report

def test_checks_find_nothing_on_a_good_round(raw):
    _, _, report = clean(raw)
    assert (report.loc[report["type"] == "Check", "count"] == 0).all()


def test_size_rows_match_the_clean_tables(raw):
    holes, shots, _ = clean(raw)
    counts = report_counts(raw)
    assert counts["Holes played"] == len(holes)
    assert counts["Rows in `shots`"] == len(shots)


def test_issues_are_counted(raw):
    counts = report_counts(raw)
    assert counts["Score-only holes: one row holding the score"] == 1
    assert counts["Holes with a missing shot"] == 1
    assert counts["Penalty strokes"] == 1
    assert counts["Final shots with a leftover distance"] == 1


def repeat_a_row(raw):
    return pd.concat([raw, raw.iloc[[0]]])


def drop_a_hole(raw):
    return raw[raw["hole_no"] != 18]


def give_player_a_second_seed(raw):
    raw.loc[0, "draft_seed"] = 2
    return raw


def give_seed_a_second_player(raw):
    return pd.concat([raw, raw.assign(player_id="p2")])


def switch_course_mid_round(raw):
    raw.loc[0, "course_no"] = 2
    return raw


def end_a_hole_differently(raw):
    raw.loc[2, "lie_after"] = "NEAR"
    return raw


def end_a_hole_on_a_penalty(raw):
    raw.loc[2, "penalty_type"] = "Strokes"
    return raw


def blank_a_normal_lie(raw):
    raw.loc[0, "lie_before"] = None
    return raw


def make_a_distance_negative(raw):
    raw.loc[0, "distance_after_inch"] = -36
    return raw


@pytest.mark.parametrize("break_round, check", [
    (repeat_a_row, "Two rows with the same hole and shot_no"),
    (drop_a_hole, "Rounds without exactly 18 holes"),
    (give_player_a_second_seed, "Players with more than one seed"),
    (give_seed_a_second_player, "Seeds shared by more than one player"),
    (switch_course_mid_round, "Rounds played on more than one course"),
    (end_a_hole_differently, "Holes not ending in the usual final lie code"),
    (end_a_hole_on_a_penalty, "Holes ending on a penalty stroke"),
    (blank_a_normal_lie, "Normal shots with a blank lie or starting distance"),
    (make_a_distance_negative, "Negative distances"),
])
def test_each_check_catches_its_problem(raw, break_round, check):
    assert report_counts(break_round(raw))[check] == 1


# Courses with suspect hole lengths

def course_with_impossible_tee_shots(n_holes, course_no=2):
    """Holes recorded as 465 yards where the tee shot finishes 10 yards from the hole."""
    rows = []
    for hole in range(1, n_holes + 1):
        rows += [
            row(hole, 1, "TEE", "NEAR", 465 * 36, 10 * 36),
            row(hole, 2, "NEAR", "END", 10 * 36, 0),
        ]
    return [r | {"course_no": course_no, "round_no": 2} for r in rows]


def test_course_with_many_impossible_tee_shots_is_flagged(raw):
    suspect = pd.DataFrame(course_with_impossible_tee_shots(51))
    _, shots, report = clean(pd.concat([raw, suspect]))
    assert report_counts(pd.concat([raw, suspect]))[
        "Courses where many tee shots travel over 400 yards"] == 1
    flagged = shots[shots["suspect_length"]]
    assert set(flagged["course_no"]) == {2}
    assert set(flagged["shot_no"]) == {1}  # Only tee shots; later shots are fine


def test_a_few_impossible_tee_shots_do_not_flag_a_course(raw):
    suspect = pd.DataFrame(course_with_impossible_tee_shots(50))
    _, shots, _ = clean(pd.concat([raw, suspect]))
    assert not shots["suspect_length"].any()
