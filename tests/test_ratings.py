"""Tests for player ratings, using made-up players whose skill we set by hand."""

import numpy as np
import pandas as pd
import pytest

from src.ratings import (
    AREAS, check_against_truth, fit_area, luck_correlation, player_ratings, round_totals,
    shrinkage_sensitivity, validate,
)


def round_rows(skills, schedule, difficulty, area="putting", year=2022, noise=None):
    """One row per player per round: strokes gained = skill + round difficulty (+ noise)."""
    rows = []
    for field, players in schedule.items():
        for i, player in enumerate(players):
            luck = noise(field, i) if noise else 0.0
            rows.append({
                "player_id": player, "event_id": f"e{year}", "round_no": field,
                "course_no": 1, "year": year, "draft_seed": sorted(skills).index(player) + 1,
                "area": area, "sg": skills[player] + difficulty[field] + luck,
            })
    return rows


def test_difficulty_adjustment_recovers_skill_from_different_schedules():
    # A only plays a hard round and a neutral one; C an easy one and the neutral one
    skills = {"A": 1.0, "B": 0.0, "C": -1.0}
    schedule = {1: ["A", "B"], 2: ["B", "C"], 3: ["A", "C"]}
    difficulty = {1: -2.0, 2: 2.0, 3: 0.0}
    fit = fit_area(pd.DataFrame(round_rows(skills, schedule, difficulty)))
    # Plain averages make A and C look the same; the adjustment separates them
    assert fit.loc["A", "raw"] == pytest.approx(fit.loc["C", "raw"])
    assert fit["adjusted"].to_dict() == pytest.approx(skills)


@pytest.fixture
def noisy_rounds():
    """X and Y are equally good (+1), but Y only played 2 of the 20 rounds."""
    skills = {"W": 0.0, "X": 1.0, "Y": 1.0, "Z": -1.0}
    schedule = {f: ["W", "X", "Z"] + (["Y"] if f <= 2 else []) for f in range(1, 21)}
    difficulty = {f: 0.0 for f in schedule}
    return pd.DataFrame(round_rows(skills, schedule, difficulty,
                                   noise=lambda f, i: 0.5 * (-1) ** (f + i)))


def test_players_with_few_rounds_are_shrunk_more(noisy_rounds):
    fit = fit_area(noisy_rounds)
    assert 0 < fit.loc["Y", "rating"] < fit.loc["Y", "adjusted"]
    assert fit.loc["Y", "rating"] < fit.loc["X", "rating"]


def test_fewer_rounds_means_more_uncertainty(noisy_rounds):
    fit = fit_area(noisy_rounds)
    assert fit.loc["Y", "sd"] > fit.loc["X", "sd"]


def test_total_is_the_sum_of_the_four_areas(noisy_rounds):
    rounds = pd.concat([noisy_rounds.assign(area=a) for a in AREAS])
    table = player_ratings(rounds)
    assert table["total"].to_numpy() == pytest.approx(table[AREAS].sum(axis=1).to_numpy())
    sds = table[[f"{a}_sd" for a in AREAS]]
    assert table["total_sd"].to_numpy() == pytest.approx(np.sqrt((sds ** 2).sum(axis=1)).to_numpy())


def test_ratings_ignore_differences_far_below_a_stroke(noisy_rounds):
    """Different computers can differ in the last digits; the ratings must not."""
    rounds = pd.concat([noisy_rounds.assign(area=a) for a in AREAS])
    nudged = rounds.assign(sg=rounds["sg"] + 1e-13)
    pd.testing.assert_frame_equal(player_ratings(rounds), player_ratings(nudged), check_exact=True)


def test_round_totals_add_up_shots_and_drop_areas_with_no_usable_shots():
    sg = pd.DataFrame({
        "event_id": "e1", "player_id": "p1", "round_no": 1, "course_no": 1,
        "year": 2022, "draft_seed": 1,
        "area": ["putting", "putting", "off_the_tee"],
        "sg": [0.25, -0.5, np.nan],  # The only tee shot has no strokes gained
    })
    totals = round_totals(sg)
    assert totals["area"].tolist() == ["putting"]
    assert totals["sg"].iloc[0] == pytest.approx(-0.25)


def test_difficulty_adjustment_works_with_many_players_and_few_rounds():
    # 120 players and 20 rounds: more columns than a small integer code can count
    rng = np.random.default_rng(0)
    skills = {f"p{i:03d}": s for i, s in enumerate(rng.normal(0, 1, 120))}
    schedule = {f: [p for p in skills if rng.random() < 0.6] for f in range(1, 21)}
    difficulty = {f: rng.normal(0, 3) for f in schedule}
    fit = fit_area(pd.DataFrame(round_rows(skills, schedule, difficulty)))
    truth = pd.Series(skills) - np.mean([skills[p] for p in fit.index])
    assert fit["adjusted"].to_numpy() == pytest.approx(truth[fit.index].to_numpy())


def all_areas(skills, schedule, difficulty, year):
    return [r for a in AREAS for r in round_rows(skills, schedule, difficulty, area=a, year=year)]


def test_validate_scores_a_perfect_prediction_as_perfect():
    skills = {"A": 1.0, "B": 0.5, "C": 0.0, "D": -1.0}
    schedule = {f: list(skills) for f in range(1, 6)}
    difficulty = {f: 0.0 for f in schedule}
    train = pd.DataFrame(all_areas(skills, schedule, difficulty, 2022))
    test = pd.DataFrame(all_areas(skills, schedule, difficulty, 2023))
    comparison, stability = validate(train, test, samples=20)
    assert set(comparison.index) == {"Our ratings", "Adjusted, not shrunk", "Raw averages", "Seed"}
    assert comparison.loc["Adjusted, not shrunk", "rank_corr"] == pytest.approx(1.0)
    assert comparison.loc["Adjusted, not shrunk", "error_strokes"] == pytest.approx(0.0, abs=1e-9)
    assert comparison.loc["Adjusted, not shrunk", "gap_size"] == pytest.approx(1.0)
    assert list(stability.index) == AREAS


def test_gap_size_shows_a_spread_that_is_too_wide():
    skills = pd.Series({"A": 1.0, "B": 0.5, "C": 0.0, "D": -1.0})
    schedule = {f: list(skills.index) for f in range(1, 6)}
    rounds = pd.DataFrame(all_areas(skills.to_dict(), schedule, {f: 0.0 for f in schedule}, 2022))
    # The truth is half as spread out as the rounds suggest
    table = check_against_truth(rounds, skills * 4 / 2, samples=20)
    assert table.loc["Adjusted, not shrunk", "gap_size"] == pytest.approx(0.5)


@pytest.fixture
def noisy_seasons():
    rng = np.random.default_rng(1)
    skills = {f"p{i:02d}": s for i, s in enumerate(rng.normal(0, 0.3, 40))}
    schedule = {f: list(skills) for f in range(1, 31)}
    difficulty = {f: 0.0 for f in schedule}
    seasons = []
    for year in (2022, 2023):
        rows = pd.DataFrame(all_areas(skills, schedule, difficulty, year))
        rows["sg"] += rng.normal(0, 1, len(rows))
        seasons.append(rows)
    return seasons


def test_luck_in_different_areas_is_unrelated_when_made_that_way(noisy_seasons):
    table = luck_correlation(noisy_seasons[0])
    off_diagonal = table.to_numpy()[~np.eye(len(AREAS), dtype=bool)]
    assert np.abs(off_diagonal).max() < 0.1


def test_shrinkage_sensitivity_has_a_row_per_scale(noisy_seasons):
    table = shrinkage_sensitivity(*noisy_seasons, scales=(0.5, 1.0, 2.0))
    assert table.index.tolist() == [0.5, 1.0, 2.0]
    # More assumed skill spread means less shrinking, so predictions spread further
    assert table["gap_size"].is_monotonic_decreasing
