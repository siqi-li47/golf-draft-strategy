"""Tests for the league rules, starting with a worked example over three holes."""

from itertools import product

import pytest

from src.rules import (
    POINTS, SubMatch, play_fixture, play_sub_match, running_score, score_fixture,
    shot_player,
)

# Partner 0 is A1 or B1 (odd holes), partner 1 is A2 or B2 (even holes)
A1 = B1 = 0
A2 = B2 = 1


def order(hole_no, swings):
    return [shot_player(hole_no, s) for s in range(1, swings + 1)]


# Shot order

def test_walkthrough_hole_1_shot_order():
    assert order(1, 4) == [A1, A2, A1, A2]  # Pair A holes out in 4
    assert order(1, 5) == [B1, B2, B1, B2, B1]  # Pair B holes out in 5


def test_walkthrough_hole_2_even_hole_partner_tees_off():
    # A2 tees off on hole 2 even though A2 tapped in on hole 1
    assert order(2, 3) == [A2, A1, A2]


def test_walkthrough_hole_3_tee_resets_to_odd_hole_partner():
    assert order(3, 5) == [A1, A2, A1, A2, A1]
    assert order(3, 4) == [B1, B2, B1, B2]


def test_tee_shots_alternate_strictly_by_hole():
    assert [shot_player(hole, 1) for hole in range(1, 19)] == [0, 1] * 9


# Holes and running score

def test_walkthrough_running_score():
    # Hole 1: A 4 vs B 5. Hole 2: 3 vs 3. Hole 3: 5 vs 4.
    assert running_score([4, 3, 5], [5, 3, 4]) == [1, 1, 0]  # 1 Up, 1 Up, All Square


# Sub-matches

def scores(results):
    """Build 18 holes of scores from pair A's view: 'w' wins, 'l' loses, 'h' halves."""
    a = {"w": 3, "l": 5, "h": 4}
    return [a[r] for r in results], [4] * len(results)


def test_match_ends_early_when_lead_exceeds_holes_left():
    a, b = scores("www" + "h" * 15)  # 3 Up after hole 3, then halves
    match = play_sub_match(a, b)
    assert (match.label, match.holes_played, match.result) == ("3 & 2", 16, "win")


def test_one_up_with_one_hole_left_plays_on():
    a, b = scores("w" + "h" * 16 + "l")  # 1 Up after 17, loses the 18th
    match = play_sub_match(a, b)
    assert (match.label, match.holes_played, match.result) == ("Halved", 18, "draw")


def test_one_up_after_18_holes():
    a, b = scores("w" + "h" * 17)
    assert play_sub_match(a, b).label == "1 Up"


def test_two_up_after_18_holes():
    a, b = scores("w" + "h" * 16 + "w")  # 1 Up with 1 left plays on, then wins it
    assert play_sub_match(a, b).label == "2 Up"


def test_largest_possible_win_is_10_and_8():
    a, b = scores("w" * 18)
    assert play_sub_match(a, b).label == "10 & 8"


def test_loss_is_from_pair_a_view():
    a, b = scores("ll" + "h" * 16)  # 2 down with 1 left, so it ends a hole early
    match = play_sub_match(a, b)
    assert (match.result, match.lead, match.label, match.holes_played) == ("loss", -2, "2 & 1", 17)


def test_sub_match_needs_18_holes():
    with pytest.raises(ValueError, match="18"):
        play_sub_match([4] * 17, [4] * 17)


# Fixtures

def finished(result, holes_played=18):
    return SubMatch(result, {"win": 1, "draw": 0, "loss": -1}[result], holes_played, "")


def test_three_wins_take_the_fixture_early():
    matches = [finished("win", 14), finished("win", 15), finished("win", 16),
               finished("loss"), finished("loss")]
    fixture = score_fixture(matches)
    # Closed after hole 16, so the two losses still on the course don't count
    assert (fixture.result, fixture.a_points, fixture.b_points) == ("win", 3.0, 0.0)


def test_two_wins_and_two_draws_reach_3_points():
    matches = [finished("win"), finished("win"), finished("draw"), finished("draw"),
               finished("loss")]
    assert score_fixture(matches).result == "win"


def test_two_and_a_half_each_is_a_drawn_fixture():
    matches = [finished("win"), finished("win"), finished("draw"), finished("loss"),
               finished("loss")]
    fixture = score_fixture(matches)
    assert (fixture.result, fixture.a_points, fixture.b_points) == ("draw", 2.5, 2.5)


def test_sub_matches_finishing_on_the_same_hole_count_together():
    matches = [finished("loss", 15), finished("loss", 15), finished("loss", 15),
               finished("win"), finished("win")]
    fixture = score_fixture(matches)
    assert (fixture.a_points, fixture.b_points) == (0.0, 3.0)


def test_early_closure_never_changes_the_fixture_result():
    # Every mix of results, with each sub-match finishing on hole 12 or 18
    for results in product(["win", "draw", "loss"], repeat=5):
        for finish in product([12, 18], repeat=5):
            matches = [finished(r, h) for r, h in zip(results, finish)]
            total = sum(POINTS[r] for r in results)
            full_result = "win" if total > 2.5 else "loss" if total < 2.5 else "draw"
            assert score_fixture(matches).result == full_result


def test_play_fixture_pairs_up_lineups_in_order():
    win, loss = scores("w" * 18), scores("l" * 18)
    halve = scores("h" * 18)
    a_lineup = [win[0], win[0], win[0], loss[0], halve[0]]
    b_lineup = [win[1], win[1], win[1], loss[1], halve[1]]
    fixture = play_fixture(a_lineup, b_lineup)
    # Pairs 1-4 all finish 10 & 8 on hole 10, closing the fixture; pair 5 doesn't count
    assert (fixture.result, fixture.a_points, fixture.b_points) == ("win", 3.0, 1.0)
