"""League evaluation: how often does each draft strategy win fixtures?

    1. Match table:  simulate once, on the courses in the data, how a sub-match's chances of
                     a win or a halve depend on the skill gap between two pairs.
    2. Fixtures:     five sub-matches are independent once the pairs are known, so
                     the chance of winning or drawing a fixture comes from combining
                     their chances exactly. A pair plays like the average of its
                     two players (shown by the pair model).
    3. Seasons:      for each simulated draft, play our team against each of the
                     other teams with random pairs and lineup order on both sides.

What players are "really" worth when the season is played can come from:

    truth:     known true skill (synthetic data), or each player's actual
               results in a later season (out of sample, as you would on real data).
    no truth:  skills drawn from each rating and its uncertainty. This only
               checks the strategy against our own ratings, so it can't show
               whether the ratings are right.

Scenarios stress-test the result: opponents who also draft by rating, and
(without truth) wider uncertainty.

Use it from a notebook:

    table = match_table(model)
    results = evaluate_scenarios(ratings, table)
"""

import numpy as np
import pandas as pd

from src.draft import N_TEAMS, ROSTER_SIZE, best_rating, by_seed, draft_plan, make_pool, run_draft
from src.pairs import PairModel, advantage_by_par, fixture_probs, simulate_points
from src.ratings import AREAS
from src.rules import HOLES, SUB_MATCHES

GAP_GRID = np.round(np.arange(-4.0, 4.0001, 0.1), 1)  # Pair skill gap, strokes per round
TABLE_SIMULATIONS = 4000
DRAFTS = 100
SEED = 0


def match_table(model: PairModel, n: int = TABLE_SIMULATIONS, seed: int = SEED) -> pd.DataFrame:
    """Chance of winning and halving a sub-match for each skill gap between two pairs."""
    average = pd.Series(0.0, index=AREAS)
    rows = []
    for gap in GAP_GRID:
        better = average + gap / len(AREAS)  # Spread over the areas; the total is what counts
        points = simulate_points(model, [(better, better)], [(average, average)], n=n, seed=seed)[:, 0]
        rows.append({"gap": gap, "win": (points == 1).mean(), "draw": (points == 0.5).mean()})
    return pd.DataFrame(rows).set_index("gap")


def fixture_outcome(gaps: np.ndarray, table: pd.DataFrame) -> tuple[float, float]:
    """Chance of winning and drawing a fixture, given the skill gap in each of its five sub-matches.

    Adds up the five sub-matches' points exactly, counting in half points (0 to 10).
    """
    win = np.interp(gaps, table.index, table["win"])
    draw = np.interp(gaps, table.index, table["draw"])
    halves = np.zeros(2 * SUB_MATCHES + 1)  # Chance of each total, in half points
    halves[0] = 1.0
    for w, d in zip(win, draw):
        loss = 1 - w - d
        # A draw adds one half point, a win two. The array is long enough that
        # np.roll never wraps a non-zero chance round to the start.
        halves = loss * halves + d * np.roll(halves, 1) + w * np.roll(halves, 2)
    return halves[SUB_MATCHES + 1:].sum(), halves[SUB_MATCHES]


def random_pairs(skills: np.ndarray, rng) -> np.ndarray:
    """Split ten players into five pairs at random, in random order; return each pair's skill."""
    return skills[rng.permutation(ROSTER_SIZE)].reshape(SUB_MATCHES, 2).mean(axis=1)


def season_value(rosters: list[list[int]], our_team: int, true_skill: np.ndarray, table, rng) -> float:
    """Our average fixture value (win + half a draw) against every other team."""
    values = []
    for team, roster in enumerate(rosters):
        if team == our_team:
            continue
        gaps = random_pairs(true_skill[rosters[our_team]], rng) - random_pairs(true_skill[roster], rng)
        win, draw = fixture_outcome(gaps, table)
        values.append(win + draw / 2)
    return float(np.mean(values))


def mixed_opponents(smart_teams: set[int]):
    """Opponent strategy: these teams draft by rating, every other team by seed."""
    seed_drafter = by_seed()

    def choose(pool, state, team, order, pick, rng):
        strategy = best_rating if team in smart_teams else seed_drafter
        return strategy(pool, state, team, order, pick, rng)
    return choose


def evaluate(ratings: pd.DataFrame, table: pd.DataFrame, strategy, smart: int = 0,
             sd_scale: float = 1.0, drafts: int = DRAFTS, n_teams: int = N_TEAMS,
             seed: int = SEED, truth: pd.Series | None = None) -> pd.DataFrame:
    """Season fixture value for each pick position, with a 95% range over drafts.

    `smart` other teams draft by rating (spread evenly through the draft order);
    the rest draft by seed. With `truth` (strokes per round, by player), seasons
    are played on it; without, on skills drawn around the ratings.
    """
    pool = make_pool(ratings["draft_seed"].to_numpy(), ratings["total"].to_numpy())
    sd = ratings["total_sd"].to_numpy() * sd_scale

    rows = []
    for position in range(n_teams):
        others = [t for t in range(n_teams) if t != position]
        chosen = np.linspace(0, len(others) - 1, smart).round().astype(int) if smart else []
        opponent = mixed_opponents({others[i] for i in chosen})
        values = []
        for d in range(drafts):
            if truth is None:
                true_skill = pool.ratings + np.random.default_rng([seed, position, d, 0]).normal(0, sd)
            else:
                true_skill = truth.loc[ratings.index].to_numpy()
            state = run_draft(pool, n_teams, position, strategy, opponent,
                              np.random.default_rng([seed, position, d, 1]),
                              np.random.default_rng([seed, position, d, 2]))
            values.append(season_value(state.rosters, position, true_skill, table,
                                       np.random.default_rng([seed, position, d, 3])))
        rows.append({"pick": position + 1, "value": np.mean(values),
                     "value_95": tuple(np.percentile(values, [2.5, 97.5]).round(3))})
    return pd.DataFrame(rows)


def evaluate_scenarios(ratings: pd.DataFrame, table: pd.DataFrame, truth: pd.Series | None = None,
                       drafts: int = DRAFTS, n_teams: int = N_TEAMS) -> pd.DataFrame:
    """Run each strategy in each scenario. Returns one row per scenario, strategy and pick."""
    others = n_teams - 1
    scenarios = {
        "Opponents draft by seed": dict(),
        "Half the opponents draft by rating": dict(smart=(others + 1) // 2),
        "All opponents draft by rating": dict(smart=others),
    }
    if truth is None:
        scenarios["Uncertainty doubled"] = dict(sd_scale=2.0)
    strategies = {"Draft plan": draft_plan(), "Best rating": best_rating, "By seed": by_seed()}
    frames = []
    for scenario, options in scenarios.items():
        for name, strategy in strategies.items():
            result = evaluate(ratings, table, strategy, drafts=drafts, n_teams=n_teams,
                              truth=truth, **options)
            frames.append(result.assign(scenario=scenario, strategy=name))
    return pd.concat(frames, ignore_index=True)


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """Average fixture value over pick positions: one row per scenario, one column per strategy."""
    return (results.groupby(["scenario", "strategy"], sort=False)["value"].mean()
            .unstack().round(3))


def edge_by_seed_quality(ratings: pd.DataFrame, table: pd.DataFrame, truth: pd.Series,
                         seed_sets: dict, drafts: int = 30) -> pd.DataFrame:
    """Fixture value of the draft plan and of drafting by seed, for differently noisy seeds.

    `seed_sets` maps a label to seeds by player. Ratings stay the same; only the
    seeds the league drafts by change.
    """
    rows = []
    for label, seeds in seed_sets.items():
        reseeded = ratings.assign(draft_seed=seeds.loc[ratings.index])
        row = {"seeds": label}
        for name, strategy in {"Draft plan": draft_plan(), "By seed": by_seed()}.items():
            row[name] = evaluate(reseeded, table, strategy, drafts=drafts, truth=truth)["value"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("seeds").round(3)


def tee_order_gains(model: PairModel, edge: float = 0.5) -> pd.DataFrame:
    """For each course, the gain from choosing the tee order, for a driver/iron-player pair.

    The driver is +edge off the tee and the iron player +edge on approach.
    """
    driver = pd.Series([edge, 0, 0, 0], index=AREAS, dtype=float)
    iron = pd.Series([0, edge, 0, 0], index=AREAS, dtype=float)
    odd_hole = np.arange(HOLES) % 2 == 0
    rows = []
    for course in model.courses:
        index = course - 3
        driver_tees = advantage_by_par(model, driver, iron)[index]
        iron_tees = advantage_by_par(model, iron, driver)[index]
        driver_odd = np.where(odd_hole, driver_tees, iron_tees).sum()
        iron_odd = np.where(odd_hole, iron_tees, driver_tees).sum()
        long_holes = course >= 4
        rows.append({"odd_minus_even": int(long_holes[odd_hole].sum() - long_holes[~odd_hole].sum()),
                     "gain": abs(driver_odd - iron_odd)})
    return (pd.DataFrame(rows).groupby("odd_minus_even")
            .agg(courses=("gain", "size"), gain=("gain", "mean")).round(3))


def pairing_comparison(table: pd.DataFrame, our_skills: np.ndarray, their_skills: np.ndarray,
                       samples: int = 2000, seed: int = SEED) -> pd.DataFrame:
    """Fixture value of stacked pairs (1+2, 3+4...) vs balanced pairs (1+10, 2+9...) vs random.

    Opponents pair at random and both sides play in random order.
    """
    rng = np.random.default_rng(seed)
    ours, theirs = np.asarray(our_skills), np.asarray(their_skills)
    ranked = np.sort(ours)[::-1]
    stacked = ranked.reshape(SUB_MATCHES, 2).mean(axis=1)
    balanced = (ranked[:SUB_MATCHES] + ranked[::-1][:SUB_MATCHES]) / 2

    def value(our_pairs) -> float:
        """Average fixture value, our pairs in random order against random opponent pairs."""
        results = [fixture_outcome(rng.permutation(our_pairs()) - random_pairs(theirs, rng), table)
                   for _ in range(samples)]
        return float(np.mean([win + draw / 2 for win, draw in results]))

    return pd.DataFrame({"value": {
        "Stacked (1+2, 3+4, ...)": value(lambda: stacked),
        "Balanced (1+10, 2+9, ...)": value(lambda: balanced),
        "Random": value(lambda: random_pairs(ours, rng)),
    }}).rename_axis("pairing").round(3)


def pairing_comparison_holes(model: PairModel, ours: pd.DataFrame, theirs: pd.DataFrame,
                             lineups: int = 40, n: int = 3000, seed: int = SEED) -> pd.DataFrame:
    """The same comparison as `pairing_comparison`, played hole by hole with the pair model.

    Uses each player's four area ratings and who hits which shot, instead of
    assuming a pair plays like the average of its two players. `ours` and
    `theirs` have one row per player with the AREAS columns and `total`.
    """
    rng = np.random.default_rng(seed)
    ranked = ours.sort_values("total", ascending=False)
    players = [row for _, row in ranked.iterrows()]
    stacked = [(players[2 * k], players[2 * k + 1]) for k in range(SUB_MATCHES)]
    balanced = [(players[k], players[-1 - k]) for k in range(SUB_MATCHES)]
    their_players = [row for _, row in theirs.iterrows()]
    values = {"Stacked (1+2, 3+4, ...)": [], "Balanced (1+10, 2+9, ...)": [], "Random": []}
    for r in range(lineups):
        shuffled = rng.permutation(ROSTER_SIZE)
        their_pairs = [(their_players[a], their_players[b]) for a, b in shuffled.reshape(SUB_MATCHES, 2)]
        order = rng.permutation(SUB_MATCHES)
        mixed = rng.permutation(ROSTER_SIZE)
        lineups_ours = {
            "Stacked (1+2, 3+4, ...)": [stacked[i] for i in order],
            "Balanced (1+10, 2+9, ...)": [balanced[i] for i in order],
            "Random": [(players[a], players[b]) for a, b in mixed.reshape(SUB_MATCHES, 2)],
        }
        for name, lineup in lineups_ours.items():  # Same random numbers for each, so they compare fairly
            values[name].append(fixture_probs(model, lineup, their_pairs, n=n, seed=seed + r)["value"])
    return pd.DataFrame({"value": {k: np.mean(v) for k, v in values.items()}}).rename_axis("pairing").round(3)
