"""The pair model: how two players score together in alternate shot.

    Roles:    on every hole played, the odd swings would be the tee player's and the
              even swings her partner's. From the data we measure, for each par,
              what share of each game area the tee player hits.
    Skill:    a pair's advantage on a hole adds up, for each area, the per-swing
              rating of whoever hits those shots times how many such swings a hole
              of that par has. Over a round each partner hits about half of every
              area, so a pair plays roughly like the average of its two players.
    Scores:   the field's real score distribution for that par, tilted towards
              lower scores just enough to match the pair's advantage. Scores stay
              whole numbers, so halved holes happen naturally.
    Courses:  the courses in the data; each pair chooses which partner tees
              off on odd holes to suit the layout.

A sub-match goes to the pair that wins more of the 18 holes. Stopping early never
changes the winner, and nor does a fixture closing at 3.0 points (both tested
against the rules engine), so all holes and matches are scored in full for speed.

Assumptions: skills simply add up, with no partnership chemistry, and playing one
ball together is no harder or more variable than playing alone. `hole_tie_rates`
checks the last one: how often holes are halved in the model and in the data.

Use it from a notebook:

    model = fit_pair_model(sg, holes, pars)
    pair_a = (ratings.loc[a1], ratings.loc[a2])
    sub_match_probs(model, pair_a, pair_b)
    fixture_probs(model, lineup_a, lineup_b)     # Each lineup is five pairs
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.clean import HOLE_KEY, ROUND_KEY
from src.par import PHYSICAL_HOLE
from src.ratings import AREAS
from src.rules import HOLES, SUB_MATCHES

PARS = [3, 4, 5]
SCORE_RANGE = np.arange(-3, 5)  # Strokes relative to par: albatross to quadruple bogey
ADVANTAGE_GRID = np.round(np.arange(-1.0, 1.0001, 0.001), 3)  # Strokes per hole
SIMULATIONS = 2000
SEED = 0


@dataclass
class PairModel:
    tee_share: pd.DataFrame  # Rows par, columns area: share of swings hit by the tee player
    swings_per_hole: pd.DataFrame  # Rows par, columns area
    swings_per_round: pd.Series  # Index area
    score_probs: pd.DataFrame  # Rows par, columns strokes relative to par
    courses: list[np.ndarray]  # Each course's 18 pars, in hole order
    shifted: np.ndarray  # Score probabilities by par, advantage on the grid, and score


def tilt(base: np.ndarray, advantages: np.ndarray) -> np.ndarray:
    """Tilt a score distribution so its average drops by each advantage.

    Each score's probability is multiplied by exp(-t * score), with t found by
    bisection: the smallest change to the field's distribution with the right
    average. Returns one row of probabilities per advantage.
    """
    target = (base * SCORE_RANGE).sum() - np.asarray(advantages)[:, None]
    low, high = np.full_like(target, -20.0), np.full_like(target, 20.0)
    for _ in range(60):
        t = (low + high) / 2
        weights = base * np.exp(-t * SCORE_RANGE)
        mean = (weights * SCORE_RANGE).sum(axis=1, keepdims=True) / weights.sum(axis=1, keepdims=True)
        too_high = mean > target
        low, high = np.where(too_high, t, low), np.where(too_high, high, t)
    weights = base * np.exp(-((low + high) / 2) * SCORE_RANGE)
    return weights / weights.sum(axis=1, keepdims=True)


def fit_pair_model(sg: pd.DataFrame, holes: pd.DataFrame, pars: pd.DataFrame) -> PairModel:
    """Measure roles, swing counts, score distributions and course layouts from the data."""
    # Every swing counts here, including tee shots with no strokes gained (suspect
    # lengths): they were still hit, and skipping them would give the next shot
    # to the wrong partner
    swings = sg.copy()
    swings["tee_player"] = (swings.groupby(HOLE_KEY).cumcount() + 1) % 2 == 1

    # Par 3s have no off-the-tee swings, so their share there never matters
    tee_share = (swings.pivot_table(index="par", columns="area", values="tee_player")
                 .reindex(index=PARS, columns=AREAS).fillna(0.5))
    holes_by_par = swings.drop_duplicates(HOLE_KEY).groupby("par").size()
    swings_per_hole = (swings.groupby(["par", "area"]).size().unstack("area")
                       .div(holes_by_par, axis=0).reindex(index=PARS, columns=AREAS).fillna(0.0))
    swings_per_round = (swings.groupby(ROUND_KEY + ["area"]).size()
                        .unstack("area", fill_value=0).mean()[AREAS])

    scored = holes.merge(pars[PHYSICAL_HOLE + ["par"]], on=PHYSICAL_HOLE)
    relative = (scored["score"] - scored["par"]).clip(SCORE_RANGE[0], SCORE_RANGE[-1])
    score_probs = (pd.crosstab(scored["par"], relative, normalize="index")
                   .reindex(index=PARS, columns=SCORE_RANGE, fill_value=0.0))

    layouts = pars.sort_values(PHYSICAL_HOLE).groupby(["event_id", "course_no"])["par"]
    courses = [p.to_numpy() for _, p in layouts if len(p) == HOLES]
    shifted = np.stack([tilt(score_probs.loc[p].to_numpy(), ADVANTAGE_GRID) for p in PARS])
    return PairModel(tee_share, swings_per_hole, swings_per_round, score_probs, courses, shifted)


def advantage_by_par(model: PairModel, tee_player: pd.Series, partner: pd.Series) -> np.ndarray:
    """Strokes per hole the pair is better than the field, for a par 3, 4 and 5."""
    per_swing_tee = (tee_player[AREAS] / model.swings_per_round).to_numpy(dtype=float)
    per_swing_partner = (partner[AREAS] / model.swings_per_round).to_numpy(dtype=float)
    share = model.tee_share.to_numpy()
    mix = share * per_swing_tee + (1 - share) * per_swing_partner
    return (model.swings_per_hole.to_numpy() * mix).sum(axis=1)


def pair_advantages(model: PairModel, player_1: pd.Series, player_2: pd.Series,
                    course: np.ndarray) -> np.ndarray:
    """Advantage on each hole, with whichever partner tees off on odd holes suits the course."""
    par_index = np.asarray(course) - PARS[0]
    odd_hole = np.arange(HOLES) % 2 == 0  # Position 0 is hole 1
    one_odd = advantage_by_par(model, player_1, player_2)  # Player 1 tees off
    two_odd = advantage_by_par(model, player_2, player_1)  # Player 2 tees off
    first = np.where(odd_hole, one_odd[par_index], two_odd[par_index])
    second = np.where(odd_hole, two_odd[par_index], one_odd[par_index])
    return first if first.sum() >= second.sum() else second


def shifted_probs(model: PairModel, par: int, advantage) -> np.ndarray:
    """Score probabilities for this par at an advantage, from the precomputed grid."""
    index = np.clip(np.rint((np.asarray(advantage) - ADVANTAGE_GRID[0]) * 1000).astype(int),
                    0, len(ADVANTAGE_GRID) - 1)
    return model.shifted[par - PARS[0], index]


def sample_scores(model: PairModel, advantages: np.ndarray, course: np.ndarray,
                  n: int, rng) -> np.ndarray:
    """Draw n rounds of hole scores (strokes) for a pair, one column per hole."""
    probs = np.stack([shifted_probs(model, par, adv) for par, adv in zip(course, advantages)])
    cumulative = np.cumsum(probs, axis=1)  # One row per hole
    draws = rng.random((n, HOLES, 1))
    picks = np.minimum((draws > cumulative[None]).sum(axis=2), len(SCORE_RANGE) - 1)
    return np.asarray(course)[None] + SCORE_RANGE[picks]


def sub_match_points(a_scores: np.ndarray, b_scores: np.ndarray) -> np.ndarray:
    """Pair A's points (1, 0.5 or 0) in each simulated sub-match, from all 18 holes."""
    holes_ahead = np.sign(b_scores - a_scores).sum(axis=1)
    return np.where(holes_ahead > 0, 1.0, np.where(holes_ahead == 0, 0.5, 0.0))


def simulate_points(model: PairModel, pairs_a: list, pairs_b: list, n: int = SIMULATIONS,
                    seed: int = SEED, course=None) -> np.ndarray:
    """Team A's points in each matchup, for n simulations. Returns shape (n, number of pairs).

    Each simulation uses one course for every matchup: the given one, or a random
    real course.
    """
    rng = np.random.default_rng(seed)
    if course is None:
        course_ids = rng.integers(0, len(model.courses), n)
        courses = model.courses
    else:
        course_ids, courses = np.zeros(n, dtype=int), [np.asarray(course)]

    points = np.empty((n, len(pairs_a)))
    for c in np.unique(course_ids):
        rows = np.flatnonzero(course_ids == c)
        for j, (pair_a, pair_b) in enumerate(zip(pairs_a, pairs_b, strict=True)):
            a = sample_scores(model, pair_advantages(model, *pair_a, courses[c]), courses[c], len(rows), rng)
            b = sample_scores(model, pair_advantages(model, *pair_b, courses[c]), courses[c], len(rows), rng)
            points[rows, j] = sub_match_points(a, b)
    return points


def summarise(points: np.ndarray, draw_at: float) -> dict:
    """Win, draw and loss shares, and the agreed objective: win + half a draw."""
    win, draw = (points > draw_at).mean(), (points == draw_at).mean()
    return {"win": win, "draw": draw, "loss": 1 - win - draw, "value": win + draw / 2}


def sub_match_probs(model: PairModel, pair_a, pair_b, **kwargs) -> dict:
    """Chance pair A wins, halves or loses a sub-match."""
    return summarise(simulate_points(model, [pair_a], [pair_b], **kwargs)[:, 0], draw_at=0.5)


def fixture_probs(model: PairModel, lineup_a: list, lineup_b: list, **kwargs) -> dict:
    """Chance team A wins, draws or loses a fixture of five pairs, played in lineup order."""
    if len(lineup_a) != SUB_MATCHES or len(lineup_b) != SUB_MATCHES:
        raise ValueError(f"A lineup has {SUB_MATCHES} pairs.")
    totals = simulate_points(model, lineup_a, lineup_b, **kwargs).sum(axis=1)
    return summarise(totals, draw_at=SUB_MATCHES / 2)


def hole_tie_rates(model: PairModel, holes: pd.DataFrame, n: int = SIMULATIONS,
                   seed: int = SEED) -> pd.Series:
    """How often a hole is halved: in the data, and between two average pairs in the model.

    In the data, every two players who played the same hole in the same round
    are compared. If pairs scored much more or less evenly than single players,
    these would differ.
    """
    hole = ["event_id", "round_no", "course_no", "hole_no"]
    counts = holes.groupby(hole + ["score"]).size()
    same = (counts * (counts - 1) / 2).groupby(level=hole).sum()
    players = holes.groupby(hole).size()
    data = same.sum() / (players * (players - 1) / 2).sum()

    rng = np.random.default_rng(seed)
    ties = []
    for c in rng.integers(0, len(model.courses), n // 100):
        course = model.courses[c]
        even = np.zeros(HOLES)
        a = sample_scores(model, even, course, 100, rng)
        b = sample_scores(model, even, course, 100, rng)
        ties.append((a == b).mean())
    return pd.Series({"data": data, "model": float(np.mean(ties))}).round(3)
