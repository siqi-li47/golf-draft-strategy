"""Player ratings: strokes gained per round in each game area, with uncertainty.

    1. Round totals:  add up each player's strokes gained per round and area.
    2. Difficulty:    fit "round result = player skill + round difficulty + luck"
                      for each area, so players are compared with whoever else
                      played that round, wherever and whenever they played.
    3. Shrinkage:     pull each skill towards 0 (the average player) according to
                      how many rounds she has and how noisy rounds are compared
                      with the differences between players. The same numbers give
                      each rating's uncertainty (a standard deviation).
    4. Total:         the sum of the four areas. Its uncertainty treats the areas
                      as independent; `luck_correlation` checks that.

Checks:

    validate:              ratings fitted on one season against the next
                           season's results, with par and strokes gained also
                           refitted on each season alone (see `pipeline.run`).
    check_against_truth:   ratings against known true skill (synthetic data).
    shrinkage_sensitivity: error with half or double the fitted skill spread.

Use it from a notebook:

    rounds = round_totals(sg)
    ratings = player_ratings(rounds)
    comparison, stability = validate(run(raw_2022).rounds, run(raw_2023).rounds)
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.clean import ROUND_KEY

AREAS = ["off_the_tee", "approach", "around_the_green", "putting"]
FIELD = ["event_id", "round_no", "course_no"]  # Everyone who played the same course that day
DECIMALS = 6  # Ratings are kept to a millionth of a stroke
BOOTSTRAP_SAMPLES = 1000
SEED = 0
METHODS = ["Our ratings", "Adjusted, not shrunk", "Raw averages", "Seed"]


def round_totals(sg: pd.DataFrame) -> pd.DataFrame:
    """Sum strokes gained per player, round and area. An area with no usable shots is blank."""
    keys = ROUND_KEY + ["course_no", "year", "draft_seed", "area"]
    totals = sg.groupby(keys)["sg"].sum(min_count=1).rename("sg").reset_index()
    return totals.dropna(subset=["sg"])


def _least_squares(rounds: pd.DataFrame):
    """Fit result = skill + field difficulty. Returns players, skills, leftover luck and noise variance."""
    players = pd.Categorical(rounds["player_id"])
    fields = pd.Categorical(rounds[FIELD].astype(str).agg("|".join, axis=1))
    n_players, n_fields = len(players.categories), len(fields.categories)

    # One column per player and one per field: result = skill + difficulty
    design = np.zeros((len(rounds), n_players + n_fields))
    # Codes can be stored as small integers, so widen them before adding
    design[np.arange(len(rounds)), players.codes.astype(np.int64)] = 1
    design[np.arange(len(rounds)), n_players + fields.codes.astype(np.int64)] = 1
    y = rounds["sg"].to_numpy()
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)

    # Skill is only defined relative to other players, so centre it on 0
    skill = coef[:n_players] - coef[:n_players].mean()
    luck = y - design @ coef
    noise_var = (luck ** 2).sum() / (len(y) - rank)
    return players, skill, luck, noise_var


def fit_area(rounds: pd.DataFrame, skill_scale: float = 1.0) -> pd.DataFrame:
    """Fit skill and round difficulty together for one area, then shrink each skill.

    Returns one row per player: rounds, the adjusted skill before shrinking
    (`adjusted`), the plain average (`raw`), the shrunk `rating` and its `sd`.
    `skill_scale` multiplies the fitted spread of skill, to test the shrinkage.
    """
    players, adjusted, _, noise_var = _least_squares(rounds)
    table = pd.DataFrame({
        "rounds": np.bincount(players.codes, minlength=len(players.categories)),
        "raw": rounds.groupby(players.codes, observed=False)["sg"].mean().to_numpy(),
        "adjusted": adjusted,
    }, index=pd.Index(players.categories, name="player_id"))

    # How much true skill varies between players, after removing the luck
    luck_var = noise_var / table["rounds"]
    skill_var = max(table["adjusted"].var() - luck_var.mean(), 1e-6) * skill_scale
    weight = skill_var / (skill_var + luck_var)
    table["rating"] = weight * table["adjusted"]
    table["sd"] = np.sqrt(weight * luck_var)
    table.attrs = {"noise_sd": np.sqrt(noise_var), "skill_sd": np.sqrt(skill_var)}
    return table


def player_ratings(rounds: pd.DataFrame, skill_scale: float = 1.0) -> pd.DataFrame:
    """Return one row per player with a rating and sd for each area, plus the total."""
    seeds = rounds.groupby("player_id")["draft_seed"].first()
    n_rounds = rounds.drop_duplicates(ROUND_KEY).groupby("player_id").size()
    table = pd.DataFrame({"draft_seed": seeds, "rounds": n_rounds})
    for area in AREAS:
        fit = fit_area(rounds[rounds["area"] == area], skill_scale)
        # Rounding drops the last digits, which can differ between computers'
        # maths libraries, so every computer drafts exactly the same way
        table[area] = fit["rating"].round(DECIMALS)
        table[f"{area}_sd"] = fit["sd"].round(DECIMALS)
    table["total"] = table[AREAS].sum(axis=1)
    table["total_sd"] = np.sqrt((table[[f"{a}_sd" for a in AREAS]] ** 2).sum(axis=1))
    return table.sort_values("total", ascending=False)


def luck_correlation(rounds: pd.DataFrame) -> pd.DataFrame:
    """How a player's luck in one area of a round goes with her luck in another.

    Luck is what's left of each round's result after skill and difficulty. The
    total's uncertainty assumes these are unrelated, so they should be near 0.
    """
    luck = {}
    for area in AREAS:
        part = rounds[rounds["area"] == area]
        luck[area] = pd.Series(_least_squares(part)[2], index=pd.MultiIndex.from_frame(part[ROUND_KEY]))
    return pd.DataFrame(luck).dropna().corr().round(3)


def _summed(rounds: pd.DataFrame, column: str, skill_scale: float = 1.0) -> pd.Series:
    """Add up one column of fit_area across the four areas, per player."""
    return sum(fit_area(rounds[rounds["area"] == a], skill_scale)[column] for a in AREAS)


def predictions(rounds: pd.DataFrame) -> pd.DataFrame:
    """Each player's strength in strokes per round, by our ratings and three simpler methods."""
    adjusted = _summed(rounds, "adjusted")
    seeds = rounds.groupby("player_id")["draft_seed"].first()
    # The seed is a rank, so turn it into strokes with its relationship in these rounds
    slope, intercept = np.polyfit(seeds[adjusted.index], adjusted, 1)
    return pd.DataFrame({
        "Our ratings": _summed(rounds, "rating"),
        "Adjusted, not shrunk": adjusted,
        "Raw averages": _summed(rounds, "raw"),
        "Seed": intercept + slope * seeds[adjusted.index],
    })


def _scores(prediction: np.ndarray, truth: np.ndarray, weight: np.ndarray) -> tuple[float, float, float]:
    """Rank correlation; typical miss in strokes (weighted); and gap size.

    Gap size is how much a 1-stroke gap in the prediction turns out to be in
    truth. Below 1, the method spreads players too far apart.
    """
    rank_corr = spearmanr(prediction, truth).statistic
    error = np.sqrt((weight * (prediction - truth) ** 2).sum() / weight.sum())
    gap = np.polyfit(prediction, truth, 1)[0]
    return rank_corr, error, gap


def compare(predicted: pd.DataFrame, truth: pd.Series, weight: pd.Series | None = None,
            samples: int = BOOTSTRAP_SAMPLES) -> pd.DataFrame:
    """Score each method against the truth, with 95% ranges from resampling players.

    Every method is scored on the same resampled players, so the "ours better"
    ranges compare like with like.
    """
    predicted = predicted.loc[truth.index]
    weight = np.ones(len(truth)) if weight is None else weight.loc[truth.index].to_numpy()
    actual = truth.to_numpy()
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(actual), len(actual)) for _ in range(samples)]
    boot = {name: np.array([_scores(p.to_numpy()[d], actual[d], weight[d]) for d in draws])
            for name, p in predicted.items()}

    def range_95(values):
        return tuple(np.percentile(values, [2.5, 97.5]).round(2))

    ours = boot["Our ratings"]
    rows = []
    for name, prediction in predicted.items():
        corr, error, gap = _scores(prediction.to_numpy(), actual, weight)
        rows.append({
            "method": name,
            "rank_corr": corr, "rank_corr_95": range_95(boot[name][:, 0]),
            "error_strokes": error, "error_95": range_95(boot[name][:, 1]),
            "gap_size": gap, "gap_size_95": range_95(boot[name][:, 2]),
            "ours_better_rank_95": range_95(ours[:, 0] - boot[name][:, 0]),
            "ours_better_error_95": range_95(boot[name][:, 1] - ours[:, 1]),
        })
    return pd.DataFrame(rows).set_index("method").round(3)


def validate(train: pd.DataFrame, test: pd.DataFrame,
             samples: int = BOOTSTRAP_SAMPLES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit on one season's rounds, predict the next season's adjusted results.

    `train` and `test` should each come from a pipeline run on that season
    alone. Returns the comparison table and how stable each area is.
    """
    truth = _summed(test, "adjusted")
    test_rounds = test.drop_duplicates(ROUND_KEY).groupby("player_id").size()
    predicted = predictions(train)
    truth = truth[truth.index.isin(predicted.index)]
    comparison = compare(predicted, truth, test_rounds, samples)

    both = pd.concat([train, test])
    stability = pd.DataFrame([{
        "area": a,
        "year_to_year_corr": np.corrcoef(*[
            fit_area(r[r["area"] == a])["adjusted"].loc[truth.index] for r in (train, test)
        ])[0, 1],
        "skill_sd": fit_area(both[both["area"] == a]).attrs["skill_sd"],
        "noise_sd": fit_area(both[both["area"] == a]).attrs["noise_sd"],
    } for a in AREAS]).set_index("area").round(3)
    return comparison, stability


def check_against_truth(rounds: pd.DataFrame, truth: pd.Series,
                        samples: int = BOOTSTRAP_SAMPLES) -> pd.DataFrame:
    """Score ratings from these rounds against each player's known true skill."""
    return compare(predictions(rounds), truth, samples=samples)


def shrinkage_sensitivity(train: pd.DataFrame, test: pd.DataFrame,
                          scales=(0.5, 1.0, 2.0)) -> pd.DataFrame:
    """Typical miss on the next season with the fitted skill spread scaled down or up.

    If the fitted amount of shrinkage is about right, 1.0 should be lowest or close.
    """
    truth = _summed(test, "adjusted")
    truth = truth[truth.index.isin(train["player_id"].unique())]
    weight = test.drop_duplicates(ROUND_KEY).groupby("player_id").size()
    rows = []
    for scale in scales:
        predicted = _summed(train, "rating", scale).loc[truth.index]
        _, error, gap = _scores(predicted.to_numpy(), truth.to_numpy(), weight[truth.index].to_numpy())
        rows.append({"skill_spread_x": scale, "error_strokes": error, "gap_size": gap})
    return pd.DataFrame(rows).set_index("skill_spread_x").round(3)
