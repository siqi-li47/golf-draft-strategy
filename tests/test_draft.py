"""Tests for the snake draft rules and strategies, using made-up player pools."""

import numpy as np
import pandas as pd
import pytest

from src.draft import (
    CAPS, DraftState, best_rating, by_seed, draft_plan, make_pool, run_draft, seed_futures,
    snake_order,
)


def rng(n=0):
    return np.random.default_rng(n)


@pytest.fixture
def pool():
    """105 players; rating falls with seed, so seed order and rating order agree."""
    seeds = np.arange(1, 106)
    return make_pool(seeds, ratings=-seeds / 50)


# Order

def test_snake_order_reverses_every_round():
    assert snake_order(3, rounds=3) == [0, 1, 2, 2, 1, 0, 0, 1, 2]


def test_every_team_gets_ten_picks():
    order = snake_order(8)
    assert len(order) == 80
    assert all(order.count(t) == 10 for t in range(8))


# Caps

def test_third_top_10_player_is_not_allowed(pool):
    state = DraftState.start(pool, 1)
    state.take(pool, 0, 0)  # Seed 1
    state.take(pool, 0, 1)  # Seed 2
    allowed = state.allowed(pool, 0)
    assert not allowed[:10].any()
    assert allowed[10]  # Seed 11 is still fine


def test_caps_are_cumulative(pool):
    state = DraftState.start(pool, 1)
    for player in [0, 1, 10, 11]:  # Seeds 1, 2, 11, 12: four from the top 20
        state.take(pool, 0, player)
    allowed = state.allowed(pool, 0)
    assert not allowed[:20].any()
    assert allowed[20]  # Seed 21 counts towards the top 30 cap, which has room


def test_taking_a_blocked_player_raises(pool):
    state = DraftState.start(pool, 1)
    state.take(pool, 0, 0)
    state.take(pool, 0, 1)
    with pytest.raises(ValueError):
        state.take(pool, 0, 2)


# Full drafts

@pytest.mark.parametrize("ours", [by_seed(), best_rating, draft_plan(draws=3)])
def test_full_draft_respects_every_rule(pool, ours):
    state = run_draft(pool, 8, 3, ours, by_seed(), rng(1), rng(2))
    picked = [p for roster in state.rosters for p in roster]
    assert all(len(r) == 10 for r in state.rosters)
    assert len(set(picked)) == 80
    for roster in state.rosters:
        seeds = pool.seeds[roster]
        for top, limit in CAPS:
            assert (seeds <= top).sum() <= limit


def test_seed_drafting_without_noise_follows_seed_order(pool):
    state = run_draft(pool, 2, 0, by_seed(noise=0), by_seed(noise=0), rng(), rng())
    assert pool.seeds[state.rosters[0][:2]].tolist() == [1, 4]  # Picks 1 and 4 of a 2-team snake
    assert pool.seeds[state.rosters[1][:2]].tolist() == [2, 3]


def test_best_rating_ignores_seed():
    pool = make_pool(np.array([1, 2, 60]), ratings=np.array([0.1, 0.2, 1.0]))
    state = DraftState.start(pool, 1)
    assert best_rating(pool, state, 0, [0], 0, rng()) == 2


def test_plan_waits_on_a_player_opponents_will_leave():
    # Player 0: best rating but a poor seed, so seed-drafting opponents leave her.
    # Player 1: slightly worse rating but seed 1, so an opponent takes her next.
    seeds = np.array([90, 1, 2, 3, 91, 92])
    ratings = np.array([1.0, 0.9, -1.0, -1.0, -1.0, -1.0])
    pool = make_pool(seeds, ratings)
    order = [0, 1, 1, 0]
    state = DraftState.start(pool, 2)
    plan = draft_plan(noise=0, draws=5)
    assert best_rating(pool, state, 0, order, 0, rng()) == 0
    assert plan(pool, state, 0, order, 0, rng()) == 1


def test_plan_takes_the_contested_player_and_waits_on_the_rest():
    # Two players opponents will leave alone (seeds 90, 91) and two they'll take.
    # With picks 0, 3 and 4 still ours, waiting on both low seeds is best:
    # take the better of the two that will go (player 2) now.
    seeds = np.array([90, 91, 1, 2, 3, 4])
    ratings = np.array([1.0, 0.95, 0.9, 0.5, -1.0, -1.0])
    pool = make_pool(seeds, ratings)
    order = [0, 1, 1, 0, 0, 1]
    plan = draft_plan(noise=0, draws=5)
    assert plan(pool, DraftState.start(pool, 2), 0, order, 0, rng()) == 2


def test_plan_respects_the_caps_it_will_face_later():
    # Both top-10 seeds are worth more than anyone else, but we can only hold two of the
    # three. Taking one now and planning on the other two later would break the cap.
    seeds = np.array([5, 6, 7, 60, 61, 62])
    ratings = np.array([1.0, 0.9, 0.8, 0.0, 0.0, 0.0])
    pool = make_pool(seeds, ratings)
    order = [0, 0, 0]
    state = DraftState.start(pool, 1)
    choose = draft_plan(noise=0, draws=2)
    picks = []
    for pick in range(3):
        player = choose(pool, state, 0, order, pick, rng())
        state.take(pool, 0, player)
        picks.append(player)
    assert sorted(picks) == [0, 1, 3]


def test_plan_breaks_an_exact_tie_towards_the_higher_rating():
    # Opponents take seed 1, so we get both other players whichever we take first:
    # 0.11 + 0.01 and 0.01 + 0.11 are the same value, though their sums differ in the last digit
    pool = make_pool(np.array([90, 91, 1]), np.array([0.11, 0.01, -1.0]))
    state = DraftState.start(pool, 2)
    plan = draft_plan(noise=0, draws=5)
    assert plan(pool, state, 0, [0, 1, 0], 0, rng()) == 0


def test_simulated_futures_follow_seed_order_without_noise(pool):
    state = DraftState.start(pool, 3)
    order = snake_order(3)
    taken_at = seed_futures(pool, state, order, team=0, start=1, stop=7, draws=2, noise=0, rng=rng())
    # Picks 1, 2, 3, 4 belong to teams 1, 2, 2, 1; 5 and 6 are ours and skipped
    for draw in taken_at:
        assert draw[:4].tolist() == [1, 2, 3, 4]
        assert np.isinf(draw[4:]).all()


def test_draft_stops_clearly_when_a_team_has_no_legal_pick():
    pool = make_pool(np.arange(1, 13), ratings=np.zeros(12))  # Only top-10 and 11-12 seeds
    with pytest.raises(ValueError, match="no player"):
        run_draft(pool, 1, 0, best_rating, best_rating, rng(), rng())
