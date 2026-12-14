"""The snake draft: rules and three drafting strategies.

    Order:   10 rounds; odd rounds go team 1 to N, even rounds N to 1.
    Caps:    cumulative limits by seed: at most 2 players from the top 10, 4 from
             the top 20, 6 from the top 30, 8 from the top 40, 10 from the top 50.
             Seeds 51 and above are unlimited.

Strategies, each choosing among the players a team is allowed to take:

    by seed:      the best seed, with some randomness. Opponents draft like this.
    best rating:  the highest rating.
    draft plan:   simulate the rest of the draft, plan all our remaining picks,
                  and take the player that gives the best plan. It can leave a
                  player for later when she will probably still be there.

`evaluate.py` runs many drafts with each strategy and plays the seasons.

Use it from a notebook:

    pool = make_pool(ratings["draft_seed"].to_numpy(), ratings["total"].to_numpy())
    state = run_draft(pool, 8, 3, draft_plan(), by_seed(), rng_ours, rng_opponents)
"""

from dataclasses import dataclass

import numpy as np

ROSTER_SIZE = 10
N_TEAMS = 8
CAPS = [(10, 2), (20, 4), (30, 6), (40, 8), (50, 10)]  # (top N seeds, max players)
OPPONENT_SEED_NOISE = 5.0  # How far opponents stray from seed order, in seed places
PLAN_CANDIDATES = 10
PLAN_DRAWS = 12


@dataclass
class Pool:
    seeds: np.ndarray
    ratings: np.ndarray  # Our estimate of each player's skill
    in_tier: np.ndarray  # One column per cap: is this player's seed inside it?


def make_pool(seeds: np.ndarray, ratings: np.ndarray) -> Pool:
    in_tier = np.column_stack([seeds <= top for top, _ in CAPS])
    return Pool(np.asarray(seeds), np.asarray(ratings, dtype=float), in_tier)


def snake_order(n_teams: int, rounds: int = ROSTER_SIZE) -> list[int]:
    """Return the team (0 to n_teams - 1) making each pick, in order."""
    order = []
    for r in range(rounds):
        teams = range(n_teams) if r % 2 == 0 else reversed(range(n_teams))
        order.extend(teams)
    return order


@dataclass
class DraftState:
    available: np.ndarray  # True for players nobody has picked
    tier_counts: np.ndarray  # One row per team: players held inside each cap
    rosters: list[list[int]]

    @classmethod
    def start(cls, pool: Pool, n_teams: int) -> "DraftState":
        return cls(np.ones(len(pool.seeds), bool), np.zeros((n_teams, len(CAPS)), int),
                   [[] for _ in range(n_teams)])

    def copy(self) -> "DraftState":
        return DraftState(self.available.copy(), self.tier_counts.copy(),
                          [r.copy() for r in self.rosters])

    def allowed(self, pool: Pool, team: int) -> np.ndarray:
        """Players this team may take now without breaking a cap."""
        full = self.tier_counts[team] >= np.array([limit for _, limit in CAPS])
        return self.available & ~(pool.in_tier & full).any(axis=1)

    def take(self, pool: Pool, team: int, player: int) -> None:
        if not self.allowed(pool, team)[player]:
            raise ValueError(f"Team {team} can't take player {player}.")
        self.available[player] = False
        self.tier_counts[team] += pool.in_tier[player]
        self.rosters[team].append(player)


def by_seed(noise: float = OPPONENT_SEED_NOISE):
    """Strategy: take the best seed allowed, after adding some randomness to each seed."""
    def choose(pool, state, team, order, pick, rng):
        noisy = pool.seeds + rng.normal(0, noise, len(pool.seeds)) if noise else pool.seeds
        return int(np.where(state.allowed(pool, team), -noisy, -np.inf).argmax())
    return choose


def best_rating(pool, state, team, order, pick, rng):
    """Strategy: take the highest-rated player allowed."""
    return int(np.where(state.allowed(pool, team), pool.ratings, -np.inf).argmax())


def seed_futures(pool: Pool, state: DraftState, order: list[int], team: int, start: int,
                 stop: int, draws: int, noise: float, rng) -> np.ndarray:
    """Simulate other teams drafting by seed from pick `start` to `stop`, skipping our picks.

    Returns, for each draw and player, the overall pick at which she's taken
    (infinity if nobody takes her). All draws run side by side, rather than
    through DraftState, because the draft plan runs this thousands of times.
    """
    limits = np.array([limit for _, limit in CAPS])
    picks = [i for i in range(start, stop) if order[i] != team]
    n = len(pool.seeds)
    taken_at = np.full((draws, n), np.inf)
    noisy = pool.seeds + rng.normal(0, noise, (len(picks), draws, n))
    available = np.repeat(state.available[None], draws, axis=0)
    counts = np.repeat(state.tier_counts[None], draws, axis=0)  # Draw, team, cap
    rows = np.arange(draws)
    for k, i in enumerate(picks):
        full = counts[:, order[i]] >= limits  # Draw, cap
        blocked = (pool.in_tier[None] & full[:, None]).any(axis=2)
        player = np.argmin(np.where(available & ~blocked, noisy[k], np.inf), axis=1)
        available[rows, player] = False
        counts[:, order[i]] += pool.in_tier[player]
        taken_at[rows, player] = i
    return taken_at


def draft_plan(candidates: int = PLAN_CANDIDATES, draws: int = PLAN_DRAWS,
               noise: float = OPPONENT_SEED_NOISE):
    """Strategy: choose this pick by planning all our remaining picks.

    Each draw simulates the other teams drafting by seed to the end of the
    draft. That gives every player a deadline: our last pick at which she's
    still there. Our later picks are then filled best rating first, each player
    at the latest free pick before her deadline, within the caps. A candidate's
    value is her rating plus the planned total, averaged over draws; the best
    value wins.

    The simulated futures are shared by all candidates, so they're compared on
    the same luck. Opponents in those futures don't see the candidate taken;
    the effect is small, and it keeps the plan fast.
    """
    limits = [limit for _, limit in CAPS]

    def choose(pool, state, team, order, pick, rng):
        ours = [i for i in range(pick, len(order)) if order[i] == team]
        allowed = state.allowed(pool, team)
        by_rating = np.argsort(-pool.ratings, kind="stable")
        shortlist = [int(p) for p in by_rating if allowed[p]][:candidates]
        if len(ours) == 1:
            return shortlist[0]

        taken_at = seed_futures(pool, state, order, team, pick + 1, ours[-1], draws, noise, rng)
        # Index of our last pick at which each player is still there; -1 if already gone
        deadlines = np.searchsorted(ours, taken_at, side="left") - 1
        deadlines[:, ~state.available] = -1
        tiers = [tuple(np.flatnonzero(row)) for row in pool.in_tier]
        start = [int(c) for c in state.tier_counts[team]]

        totals = [0.0] * len(shortlist)
        for deadline in deadlines:
            # Only players still there at our next pick can fill a later one
            eligible = [(int(p), int(deadline[p])) for p in by_rating if deadline[p] >= 1]
            for c, candidate in enumerate(shortlist):
                held = start.copy()
                for tier in tiers[candidate]:
                    held[tier] += 1
                used = [True] + [False] * (len(ours) - 1)  # Pick 0 is the candidate
                total, filled = pool.ratings[candidate], 1
                for player, last in eligible:
                    if filled == len(ours):
                        break
                    if player == candidate or any(held[x] >= limits[x] for x in tiers[player]):
                        continue
                    slot = next((s for s in range(last, 0, -1) if not used[s]), None)
                    if slot is None:
                        continue
                    used[slot] = True
                    for tier in tiers[player]:
                        held[tier] += 1
                    total += pool.ratings[player]
                    filled += 1
                totals[c] += total
        # Rounded so that an exact tie goes to the higher-rated candidate (listed first)
        return shortlist[int(np.argmax(np.round(np.array(totals) / draws, 9)))]
    return choose


def run_draft(pool: Pool, n_teams: int, our_team: int, ours, opponent,
              rng_ours, rng_opponents) -> DraftState:
    """Run a full draft with our strategy for one team and the opponent strategy for the rest.

    Opponents get their own random numbers, so their randomness is the same
    whichever strategy we use.
    """
    order = snake_order(n_teams)
    state = DraftState.start(pool, n_teams)
    for pick, team in enumerate(order):
        if not state.allowed(pool, team).any():
            raise ValueError(f"Team {team} has no player it's allowed to take.")
        if team == our_team:
            player = ours(pool, state, team, order, pick, rng_ours)
        else:
            player = opponent(pool, state, team, order, pick, rng_opponents)
        state.take(pool, team, player)
    return state
