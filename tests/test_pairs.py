"""Tests for the pair model, using a small hand-built model."""

import numpy as np
import pandas as pd
import pytest

from src.pairs import (
    ADVANTAGE_GRID, PARS, SCORE_RANGE, PairModel, advantage_by_par, fit_pair_model, fixture_probs,
    hole_tie_rates, pair_advantages, sample_scores, sub_match_points, sub_match_probs, tilt,
)
from src.ratings import AREAS
from src.rules import play_sub_match

# 4 par 3s, 10 par 4s, 4 par 5s: par 3s on odd holes only
COURSE = np.array([3, 4, 3, 4, 3, 4, 3, 4, 4, 4, 4, 4, 4, 5, 4, 5, 5, 5])


def toy_model():
    """Simple roles: on a par 3 the tee player hits the approach; on a par 4 or 5 she drives
    and her partner hits the approach. Swing counts match one round of COURSE."""
    tee_share = pd.DataFrame([[0.5, 1.0, 0.0, 0.5], [1.0, 0.0, 0.5, 0.5], [1.0, 0.0, 0.5, 0.5]],
                             index=PARS, columns=AREAS)
    per_hole = pd.DataFrame([[0, 1, 0.5, 1.5], [1, 1, 0.5, 1.5], [1, 2, 0.5, 1.5]],
                            index=PARS, columns=AREAS, dtype=float)
    counts = pd.Series(COURSE).value_counts()
    per_round = sum(per_hole.loc[p] * counts[p] for p in PARS)
    base = np.array([0, 0, 0.15, 0.65, 0.17, 0.03, 0, 0])
    score_probs = pd.DataFrame([base] * 3, index=PARS, columns=SCORE_RANGE)
    shifted = np.stack([tilt(base, ADVANTAGE_GRID)] * 3)
    return PairModel(tee_share, per_hole, per_round, score_probs, [COURSE], shifted)


def player(off=0.0, app=0.0, arg=0.0, putt=0.0):
    return pd.Series([off, app, arg, putt], index=AREAS)


AVERAGE = player()


# Score distributions

def test_no_advantage_leaves_the_field_distribution_unchanged():
    base = np.array([0, 0, 0.15, 0.65, 0.17, 0.03, 0, 0])
    assert tilt(base, [0.0])[0] == pytest.approx(base)


def test_advantage_lowers_the_average_score_by_exactly_that_much():
    base = np.array([0, 0, 0.15, 0.65, 0.17, 0.03, 0, 0])
    shifted = tilt(base, [0.1])[0]
    assert (shifted * SCORE_RANGE).sum() == pytest.approx((base * SCORE_RANGE).sum() - 0.1)
    assert shifted.sum() == pytest.approx(1.0)


# Pair skill

def test_two_average_players_have_no_advantage():
    assert advantage_by_par(toy_model(), AVERAGE, AVERAGE) == pytest.approx([0, 0, 0])


def test_identical_players_gain_their_rating_over_a_round():
    model = toy_model()
    good = player(0.4, 0.3, 0.1, 0.2)  # +1.0 per round
    assert pair_advantages(model, good, good, COURSE).sum() == pytest.approx(1.0)


def test_pair_plays_like_the_average_of_its_players_on_a_balanced_course():
    # Same pars in the same order on odd and even holes, so each partner hits half of everything
    balanced = np.array([4, 4, 3, 3, 5, 5, 4, 4, 4, 4, 3, 3, 4, 4, 5, 5, 4, 4])
    model = toy_model()
    a, b = player(off=1.0), player(app=1.0)  # +1.0 per round each
    assert pair_advantages(model, a, b, balanced).sum() == pytest.approx(1.0)


def test_a_lopsided_course_lets_a_pair_beat_its_average():
    model = toy_model()
    a, b = player(off=1.0), player(app=1.0)
    assert pair_advantages(model, a, b, COURSE).sum() > 1.0


def test_driver_should_tee_off_on_a_par_4():
    model = toy_model()
    driver = player(off=1.0)
    par_4 = PARS.index(4)
    assert advantage_by_par(model, driver, AVERAGE)[par_4] > advantage_by_par(model, AVERAGE, driver)[par_4]


def test_tee_order_suits_the_layout():
    # All par 3s are on odd holes, so the approach specialist should tee off on odd holes:
    # she then hits the par 3 tee shots and her partner's par 4 approaches on even holes
    model = toy_model()
    approach = player(app=1.0)
    chosen = pair_advantages(model, approach, AVERAGE, COURSE).sum()
    swapped = pair_advantages(model, AVERAGE, approach, COURSE)
    assert chosen == pytest.approx(pair_advantages(model, AVERAGE, approach, COURSE).sum())
    assert chosen >= swapped.sum()


# Matches

def test_sub_match_points_agree_with_the_rules_engine():
    rng = np.random.default_rng(1)
    a = rng.integers(3, 7, (300, 18))
    b = rng.integers(3, 7, (300, 18))
    expected = [{"win": 1.0, "draw": 0.5, "loss": 0.0}[play_sub_match(list(x), list(y)).result]
                for x, y in zip(a, b)]
    assert sub_match_points(a, b).tolist() == expected


def test_sampled_scores_are_whole_numbers_around_par():
    scores = sample_scores(toy_model(), np.zeros(18), COURSE, 500, np.random.default_rng(0))
    assert scores.dtype.kind == "i"
    assert abs((scores - COURSE).mean() - 0.08) < 0.03  # The base distribution averages +0.08


def test_equal_pairs_win_equally_often():
    model = toy_model()
    result = sub_match_probs(model, (AVERAGE, AVERAGE), (AVERAGE, AVERAGE), n=4000)
    assert abs(result["win"] - result["loss"]) < 0.04
    assert result["value"] == pytest.approx(0.5, abs=0.02)


def test_better_pair_wins_more_often():
    model = toy_model()
    good = player(0.8, 0.6, 0.2, 0.4)  # +2.0 per round each
    result = sub_match_probs(model, (good, good), (AVERAGE, AVERAGE), n=2000)
    assert result["win"] > 0.6 > result["loss"]


def test_fixture_probabilities_add_up_and_need_five_pairs():
    model = toy_model()
    lineup = [(AVERAGE, AVERAGE)] * 5
    result = fixture_probs(model, lineup, lineup, n=500)
    assert result["win"] + result["draw"] + result["loss"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="five|5"):
        fixture_probs(model, lineup[:4], lineup[:4])


# Fitting roles from shots

def test_a_tee_shot_with_no_strokes_gained_still_takes_a_turn():
    """On a suspect course the tee shot has no strokes gained, but it was still hit,
    so the approach is the partner's."""
    hole = {"event_id": "e1", "player_id": "p1", "round_no": 1, "course_no": 1, "hole_no": 1, "par": 4}
    sg = pd.DataFrame([
        hole | {"shot_no": 1, "area": "off_the_tee", "sg": np.nan},
        hole | {"shot_no": 2, "area": "approach", "sg": 0.1},
        hole | {"shot_no": 3, "area": "around_the_green", "sg": 0.0},
        hole | {"shot_no": 4, "area": "putting", "sg": 0.0},
    ])
    # Score-only holes 2 and 3 give the model a par 3 and a par 5 to fit as well
    holes = pd.DataFrame({"event_id": "e1", "course_no": 1, "hole_no": [1, 2, 3], "score": [4, 3, 5]})
    pars = holes[["event_id", "course_no", "hole_no"]].assign(par=[4, 3, 5])
    model = fit_pair_model(sg, holes, pars)
    assert model.tee_share.loc[4, "off_the_tee"] == 1.0
    assert model.tee_share.loc[4, "approach"] == 0.0
    assert model.swings_per_hole.loc[4, "off_the_tee"] == 1.0


def test_hole_tie_rate_in_the_data_counts_pairs_of_players():
    # Three players on one hole: scores 4, 4, 5 make one tie among three pairs
    holes = pd.DataFrame({"event_id": "e", "round_no": 1, "course_no": 1, "hole_no": 1,
                          "player_id": ["a", "b", "c"], "score": [4, 4, 5]})
    rates = hole_tie_rates(toy_model(), holes, n=1000)
    assert rates["data"] == pytest.approx(1 / 3, abs=1e-3)
    assert 0 < rates["model"] < 1
