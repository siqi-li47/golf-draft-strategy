"""Tests for the synthetic tour, and for the whole pipeline run on it against the truth."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.clean import HOLE_KEY
from src.pipeline import run
from src.synthetic import LIES, Settings, make_world, seeds_from_skill

GROUP_OF = {  # What each planted lie should be decoded as
    "trees": "recovery", "water": "penalty_area",
    "out_of_bounds": "stroke_and_distance", "lost_ball": "stroke_and_distance",
}


@pytest.fixture(scope="module")
def world():
    settings = Settings(events={2022: 8, 2023: 4}, truth_rounds=12, seed=3)
    return make_world(settings)


@pytest.fixture(scope="module")
def fit(world):
    raw, _ = world
    return run(raw)


# The generator

def test_same_settings_give_the_same_tour(world):
    raw, _ = world
    again, _ = make_world(Settings(events={2022: 8, 2023: 4}, truth_rounds=12, seed=3))
    pd.testing.assert_frame_equal(raw, again)


def test_file_has_the_expected_columns_and_scrambled_codes(world):
    raw, truth = world
    assert {"event_id", "player_id", "round_no", "hole_no", "shot_no", "lie_before",
            "lie_after", "distance_before_inch", "penalty_type", "draft_seed"} <= set(raw.columns)
    codes = set(raw["lie_before"].dropna()) | set(raw["lie_after"].dropna())
    assert codes <= set(truth.lie_codes.values())
    assert all(code.startswith("LIE_") for code in codes)


def test_scores_look_like_tour_golf(world):
    raw, truth = world
    scores = raw.groupby(HOLE_KEY + ["course_no"])["shot_no"].max().rename("score").reset_index()
    scores = scores.merge(truth.holes, on=["event_id", "course_no", "hole_no"])
    per_par = scores.groupby("par")["score"].mean()
    assert per_par[3] == pytest.approx(3.1, abs=0.15)
    assert per_par[4] == pytest.approx(4.0, abs=0.15)
    assert per_par[5] == pytest.approx(4.6, abs=0.2)


def test_seeds_are_a_rank_and_noise_weakens_them():
    rng = np.random.default_rng(0)
    skill = pd.Series(rng.normal(0, 1, 200))
    exact = seeds_from_skill(skill, 0.0, rng)
    noisy = seeds_from_skill(skill, 2.0, rng)
    assert sorted(exact) == list(range(1, 201))
    assert spearmanr(exact, -skill).statistic == pytest.approx(1.0)
    assert spearmanr(noisy, -skill).statistic < 0.7


# The pipeline against the truth

def test_cleaning_finds_the_copied_courses(fit, world):
    _, truth = world
    suspect = fit.shots.loc[fit.shots["suspect_length"], ["event_id", "course_no"]].drop_duplicates()
    assert set(map(tuple, suspect.to_numpy())) == set(truth.copied_courses)


def test_every_lie_code_is_decoded(fit, world):
    _, truth = world
    for name in LIES:
        code = truth.lie_codes[name]
        if code in fit.lies.index:
            assert fit.lies.loc[code, "group"] == GROUP_OF.get(name, name), name


def test_par_is_nearly_always_right(fit, world):
    _, truth = world
    both = fit.pars.merge(truth.holes, on=["event_id", "course_no", "hole_no"], suffixes=("", "_true"))
    assert (both["par"] == both["par_true"]).mean() > 0.97


def test_ratings_rank_true_skill_better_than_the_seeds(fit, world):
    _, truth = world
    players = truth.players.set_index("player_id").loc[fit.ratings.index]
    ours = spearmanr(fit.ratings["total"], players["true_2023"]).statistic
    seeds = spearmanr(-fit.ratings["draft_seed"], players["true_2023"]).statistic
    assert ours > 0.8
    assert ours > seeds
