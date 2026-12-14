"""Tests for the league evaluation, using the hand-built pair model from the pair tests."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    evaluate, fixture_outcome, match_table, mixed_opponents, pairing_comparison,
    pairing_comparison_holes, random_pairs, summary,
)
from src.draft import DraftState, best_rating, make_pool
from src.pairs import fixture_probs
from src.ratings import AREAS
from test_pairs import toy_model


@pytest.fixture(scope="module")
def table():
    return match_table(toy_model(), n=1500)


def test_match_table_is_fair_at_zero_and_rises_with_the_gap(table):
    assert table.loc[0.0, "win"] == pytest.approx(1 - table.loc[0.0, "win"] - table.loc[0.0, "draw"], abs=0.04)
    assert table.loc[2.0, "win"] > table.loc[0.0, "win"] > table.loc[-2.0, "win"]


def test_fixture_outcome_matches_known_cases():
    certain = pd.DataFrame({"win": [0.0, 1.0], "draw": [0.0, 0.0]}, index=[-1.0, 1.0])
    assert fixture_outcome(np.full(5, 1.0), certain) == (1.0, 0.0)
    coin = pd.DataFrame({"win": [0.5, 0.5], "draw": [0.0, 0.0]}, index=[-1.0, 1.0])
    win, draw = fixture_outcome(np.zeros(5), coin)
    assert (win, draw) == pytest.approx((0.5, 0.0))  # 5 coin flips: no 2.5-2.5 possible
    halves = pd.DataFrame({"win": [0.0, 0.0], "draw": [1.0, 1.0]}, index=[-1.0, 1.0])
    assert fixture_outcome(np.zeros(5), halves) == pytest.approx((0.0, 1.0))  # Five halves: 2.5-2.5


def test_shortcut_agrees_with_full_simulation(table):
    model = toy_model()
    good = pd.Series(0.25, index=AREAS)  # +1.0 per round
    average = pd.Series(0.0, index=AREAS)
    full = fixture_probs(model, [(good, good)] * 5, [(average, average)] * 5, n=3000)
    win, draw = fixture_outcome(np.full(5, 1.0), table)
    assert win == pytest.approx(full["win"], abs=0.04)
    assert draw == pytest.approx(full["draw"], abs=0.03)


def test_random_pairs_average_two_players_each():
    skills = np.arange(10, dtype=float)
    pairs = random_pairs(skills, np.random.default_rng(0))
    assert len(pairs) == 5
    assert pairs.sum() == pytest.approx(skills.sum() / 2)


def test_mixed_opponents_only_smart_teams_draft_by_rating():
    pool = make_pool(np.array([1, 2, 60]), ratings=np.array([0.0, 0.0, 1.0]))
    state = DraftState.start(pool, 2)
    choose = mixed_opponents({1})
    assert choose(pool, state, 1, [0, 1], 0, np.random.default_rng()) == 2  # By rating
    assert pool.seeds[choose(pool, state, 0, [0, 1], 0, np.random.default_rng())] <= 2  # By seed


def test_pairing_choice_does_not_matter_when_pairs_average_their_players(table):
    ours = np.linspace(1.5, 0.0, 10)
    result = pairing_comparison(table, ours, np.zeros(10), samples=300)
    assert result["value"].max() - result["value"].min() < 0.02


def test_evaluate_gives_a_value_for_every_pick(table):
    seeds = np.arange(1, 61)
    ratings = pd.DataFrame({"draft_seed": seeds, "total": -seeds / 30, "total_sd": 0.1})
    result = evaluate(ratings, table, best_rating, drafts=3, n_teams=2)
    assert result["pick"].tolist() == [1, 2]
    assert result["value"].between(0, 1).all()


def test_seasons_played_on_the_truth_reward_the_truly_better_team(table):
    # Ratings say seed order is right, but the truth is the other way round
    seeds = np.arange(1, 61)
    ratings = pd.DataFrame({"draft_seed": seeds, "total": -seeds / 30, "total_sd": 0.1},
                           index=[f"p{s}" for s in seeds])
    truth = pd.Series(seeds / 30.0, index=ratings.index)
    on_ratings = evaluate(ratings, table, best_rating, drafts=2, n_teams=2)
    on_truth = evaluate(ratings, table, best_rating, drafts=2, n_teams=2, truth=truth)
    assert on_ratings["value"].mean() > 0.5 > on_truth["value"].mean()


def test_summary_has_a_column_per_strategy():
    results = pd.DataFrame({"scenario": ["s"] * 4, "strategy": ["a", "a", "b", "b"],
                            "pick": [1, 2, 1, 2], "value": [0.5, 0.7, 0.4, 0.4]})
    assert summary(results).loc["s"].to_dict() == {"a": 0.6, "b": 0.4}


def test_hole_by_hole_pairing_makes_no_difference_for_identical_players():
    model = toy_model()
    ours = pd.DataFrame([dict(zip(AREAS, [0.1] * 4))] * 10).assign(total=0.4)
    theirs = pd.DataFrame([dict(zip(AREAS, [0.0] * 4))] * 10).assign(total=0.0)
    result = pairing_comparison_holes(model, ours, theirs, lineups=3, n=500)
    assert len(result) == 3
    assert result["value"].max() - result["value"].min() < 1e-9  # Same random numbers each time
