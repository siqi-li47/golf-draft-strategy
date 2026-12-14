"""A made-up golf tour, recorded shot by shot, with a known truth to test against.

Real shot-level data can't tell you whether a method found the right answer,
because nobody knows each player's true skill. Here we do. Every number below
is a plain golf assumption, not fitted to any real data set.

    Players:  each has a skill in four game areas (off the tee, approach,
              around the green, putting). Skills drift a little each season.
    Tour:     two seasons of four-round events. Stronger players enter fewer
              events, as top players often split their time between tours.
    Shots:    every swing moves the ball from one lie and distance to another,
              by simple rules: how far a player can hit from each lie, how
              close to the hole a shot finishes, and what can go wrong (rough,
              bunkers, water, out of bounds).
    Weather:  each round on each course has its own conditions, shared by
              everyone who played it.
    Seeds:    a ranking from last season's true skill plus noise, so they are
              a rough guide to skill. How rough is a setting.
    File:     one row per stroke, in the usual shot-level format. Lie codes are
              anonymised (LIE_1 to LIE_14) in a random order.

Problems are planted on purpose, so the cleaning has something to find:
score-only rounds, a few missing shots, penalty rows with a stray lie, holed
shots with a leftover distance, and two courses whose recorded hole lengths
were copied from another course.

The truth comes back alongside the file: each player's true skill, the real
par of every hole, what each lie code means, and which courses were copied.
A player's true total skill is measured the same way a rating is meant to be
read: strokes per round better than the average player in the pool.

Use it from a notebook:

    raw, world = make_world()
    world.players            # True skills and seeds
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtri

AREAS = ["off_the_tee", "approach", "around_the_green", "putting"]
INCHES_PER_YARD = 36

# Lies, in the order the simulation uses them
LIES = ["tee", "holed", "green", "fringe", "greenside_bunker", "fairway", "light_rough",
        "rough", "heavy_rough", "fairway_bunker", "trees", "water", "out_of_bounds", "lost_ball"]
(TEE, HOLED, GREEN, FRINGE, GS_BUNKER, FAIRWAY, LIGHT, ROUGH, HEAVY, FW_BUNKER,
 TREES, WATER, OOB, LOST) = range(len(LIES))

# How far a player can hit from each lie, in yards (the tee is set by driving skill)
REACH = {FAIRWAY: 255, LIGHT: 245, ROUGH: 225, HEAVY: 185, FW_BUNKER: 200,
         GS_BUNKER: 60, FRINGE: 60}
# How much worse than the fairway a shot finishes from each lie
PROXIMITY = {TEE: 1.0, FAIRWAY: 1.0, LIGHT: 1.12, ROUGH: 1.45, HEAVY: 2.0, FW_BUNKER: 1.6,
             GS_BUNKER: 2.2, FRINGE: 0.9}
# Where a long shot that misses the fairway ends up (relative weights)
LONG_MISS = {LIGHT: 0.12, ROUGH: 0.14, HEAVY: 0.05, FW_BUNKER: 0.05}
LONG_TROUBLE = {TREES: 0.03, WATER: 0.008, OOB: 0.005, LOST: 0.003}
# Where a shot at the green that misses it ends up, if not the fringe
GREEN_MISS = {GS_BUNKER: 0.30, ROUGH: 0.44, LIGHT: 0.15, HEAVY: 0.09, WATER: 0.02}

MAX_SWINGS = 16
UNIFORMS = 10  # Random numbers each ball uses per swing


@dataclass
class Settings:
    players: int = 105
    events: dict = field(default_factory=lambda: {2022: 22, 2023: 14})
    rounds_per_event: int = 4
    two_course_events: float = 0.3  # Share of events played over two courses
    seed_noise: float = 1.0  # Seed noise, as a multiple of the spread of true skill
    year_to_year: float = 0.9  # Correlation of a player's skill from one season to the next
    weather_sd: float = 0.15
    score_only_rounds: float = 0.01
    missing_shot_holes: int = 4
    club_recorded: float = 0.45
    truth_rounds: int = 60  # Rounds per player used to measure true skill
    seed: int = 0


@dataclass
class World:
    settings: Settings
    players: pd.DataFrame  # One row per player: seed and true skills
    holes: pd.DataFrame  # One row per physical hole: true par and length
    lie_codes: dict  # Lie name -> anonymised code
    copied_courses: list  # (event_id, course_no) whose recorded lengths are wrong


@dataclass
class Balls:
    """One ball per player per hole, played together so the work is vectorised."""
    length: np.ndarray  # Yards from tee to hole, as played
    par: np.ndarray
    skill: np.ndarray  # Shape (n, 4), one column per area, in standard units
    weather: np.ndarray
    green_radius: np.ndarray


def _normal(u):
    return ndtri(np.clip(u, 1e-9, 1 - 1e-9))


def _choose(weights: dict, u: np.ndarray, scale: dict | None = None) -> np.ndarray:
    """Pick a lie for each ball from relative weights, using one uniform per ball."""
    keys = list(weights)
    w = np.stack([np.full(len(u), weights[k], dtype=float) * (scale.get(k, 1.0) if scale else 1.0)
                  for k in keys], axis=1)
    cumulative = np.cumsum(w / w.sum(axis=1, keepdims=True), axis=1)
    return np.asarray(keys)[(u[:, None] > cumulative).sum(axis=1).clip(max=len(keys) - 1)]


def play_holes(balls: Balls, uniforms: np.ndarray) -> tuple[dict, np.ndarray]:
    """Play every ball to the hole, one swing at a time.

    `uniforms` has shape (n, MAX_SWINGS, UNIFORMS). Sharing the same numbers
    across players makes their results directly comparable, which is how true
    skill is measured.

    Returns one record per stroke (swings and penalty strokes), as arrays, and
    each ball's score.
    """
    n = len(balls.par)
    lie = np.full(n, TEE)
    yards = balls.length.astype(float).copy()
    strokes = np.zeros(n, dtype=int)
    rows = {k: [] for k in ["ball", "shot_no", "lie_before", "lie_after", "yards_before",
                            "yards_after", "club", "penalty"]}

    def record(i, shot_no, before, after, y_before, y_after, club, penalty):
        for key, value in zip(rows, (i, shot_no, before, after, y_before, y_after, club, penalty)):
            rows[key].append(np.broadcast_to(value, len(i)).copy() if np.ndim(value) == 0 else value)

    for swing in range(MAX_SWINGS):
        i = np.flatnonzero(lie != HOLED)
        if len(i) == 0:
            break
        u = uniforms[i, swing]
        l, d, par = lie[i], yards[i], balls.par[i]
        z = balls.skill[i]
        w = balls.weather[i]
        new_lie = np.full(len(i), HOLED)
        new_d = np.zeros(len(i))

        if swing == MAX_SWINGS - 1:  # Pick up: the hole is finished on the next stroke
            putt = np.ones(len(i), bool)
        else:
            putt = (l == GREEN) | ((l == FRINGE) & (u[:, 0] < 0.75))
        chip_out = (l == TREES) & ~putt
        tee_long = (l == TEE) & (par >= 4)
        drive = 285 + 6 * z[:, 0] + 12 * _normal(u[:, 1])
        reach = np.select([tee_long, l == TEE], [drive, np.inf],
                          default=np.vectorize(lambda x: REACH.get(x, 0))(l))
        go = ~putt & ~chip_out & (d <= reach)
        advance = ~putt & ~chip_out & ~go
        area = np.select([tee_long, putt, d > 100], [0, 3, 1], default=2)
        z_area = z[np.arange(len(i)), area]

        # Putts: the chance of holing falls with distance; a miss leaves a short one
        if putt.any():
            p = putt
            feet = np.maximum(d[p] * 3, 0.5)
            chance = expit(4.9 - 2.12 * np.log(feet) + 0.13 * z_area[p] - w[p]
                           - 0.3 * (l[p] == FRINGE))
            made = (u[p, 1] < chance) | (swing == MAX_SWINGS - 1)
            leave = (0.6 + 0.085 * feet) * np.exp(0.5 * _normal(u[p, 2]) - 0.05 * z_area[p]) / 3
            new_lie[p] = np.where(made, HOLED, GREEN)
            new_d[p] = np.where(made, 0.0, leave)

        # From the trees: chip back out sideways
        if chip_out.any():
            c = chip_out
            new_d[c] = np.maximum(d[c] - (30 + 60 * u[c, 1]), 15)
            new_lie[c] = np.where(u[c, 2] < 0.6, FAIRWAY, ROUGH)

        # Too far to reach the green: advance the ball and land somewhere
        if advance.any():
            a = advance
            carry = np.where(tee_long[a], drive[a], reach[a] * (1 + 0.04 * _normal(u[a, 1])))
            landed = np.abs(d[a] - carry) + np.abs(5 * _normal(u[a, 3]))
            accuracy = np.where(tee_long[a], z[a, 0], z[a, 1])
            fairway = expit(logit(np.where(tee_long[a], 0.58, 0.65)) + 0.15 * accuracy - 1.5 * w[a])
            trouble = np.exp(-0.15 * accuracy + 2 * w[a])
            missed = _choose({**LONG_MISS, **LONG_TROUBLE}, u[a, 4],
                             {k: trouble for k in LONG_TROUBLE})
            missed = np.where(landed < 40, np.select([missed == FW_BUNKER, missed == TREES],
                                                     [GS_BUNKER, ROUGH], default=missed), missed)
            new_lie[a] = np.where(u[a, 2] < fairway, FAIRWAY, missed)
            new_d[a] = landed

        # Within reach: go for the green
        if go.any():
            g = go
            dg = d[g]
            ratio = 0.055 * (1 + 1.0 * np.exp(-dg / 30)) + 0.00015 * np.maximum(dg - 150, 0)
            lie_factor = np.vectorize(lambda x: PROXIMITY.get(x, 1.0))(l[g])
            finish = dg * ratio * lie_factor * np.exp(-0.10 * z_area[g] + w[g] + 0.55 * _normal(u[g, 1]))
            holed = u[g, 4] < (0.004 + 0.08 * np.exp(-dg / 10)) * np.exp(0.1 * z_area[g])
            stuck = (l[g] == GS_BUNKER) & (u[g, 5] < 0.07)
            radius = balls.green_radius[i[g]]
            weights = dict(GREEN_MISS)
            miss = _choose(weights, u[g, 3])
            miss = np.where((miss == WATER) & (dg <= 100), ROUGH, miss)
            miss = np.where(finish < radius + 4, FRINGE, miss)
            outcome = np.where(finish < radius, GREEN, miss)
            outcome = np.where(stuck, GS_BUNKER, np.where(holed, HOLED, outcome))
            new_lie[g] = outcome
            new_d[g] = np.select([holed, stuck], [0.0, dg * 0.9], default=finish)

        club = np.select(
            [putt, (l == FRINGE) | (l == GS_BUNKER) | (l == TREES), tee_long & (u[:, 6] < 0.85),
             tee_long, d > 230, d > 195, d > 115],
            ["Putter", "Wedge", "Driver", "Wood", "Wood", "Hybrid", "Iron"], default="Wedge")
        club = np.where(u[:, 9] < 0.45, club, None)

        # Out of bounds and lost balls have no finishing distance
        after_yards = np.where(np.isin(new_lie, [OOB, LOST]), np.nan, new_d)
        record(i, strokes[i] + 1, l, new_lie, d, after_yards, club, None)
        strokes[i] += 1

        # Penalty stroke: a drop near the water, or replay from the same spot
        water = new_lie == WATER
        replay = np.isin(new_lie, [OOB, LOST])
        pen = water | replay
        if pen.any():
            drop_lie = np.where(u[:, 7] < 0.5, ROUGH, FAIRWAY)
            next_lie = np.select([water, replay], [drop_lie, l], default=new_lie)
            next_d = np.select([water, replay], [new_d + 5 * u[:, 8], d], default=new_d)
            kind = np.select([water, new_lie == OOB], ["penalty_area", "out_of_bounds"],
                             default="lost_ball")
            stray = np.where(u[:, 9] > 0.99, new_lie, -1)  # A few penalty rows keep a lie
            record(i[pen], strokes[i[pen]] + 1, stray[pen], next_lie[pen], np.nan,
                   next_d[pen], None, kind[pen])
            strokes[i[pen]] += 1
            new_lie, new_d = np.where(pen, next_lie, new_lie), np.where(pen, next_d, new_d)

        lie[i], yards[i] = new_lie, new_d

    return {k: np.concatenate(v) for k, v in rows.items()}, strokes


def make_courses(n: int, rng) -> list[tuple[np.ndarray, np.ndarray]]:
    """Make n courses: 18 pars and lengths each, mostly par 72."""
    courses = []
    for _ in range(n):
        par3s = rng.choice([3, 4, 4, 4, 5])
        par5s = rng.choice([3, 4, 4, 5]) if par3s >= 4 else 3
        pars = np.array([3] * par3s + [5] * par5s + [4] * (18 - par3s - par5s))
        rng.shuffle(pars)
        lengths = np.select([pars == 3, pars == 4], [rng.uniform(150, 235, 18), rng.uniform(350, 480, 18)],
                            default=rng.uniform(525, 600, 18)).round()
        courses.append((pars, lengths))
    return courses


def make_players(s: Settings, rng) -> pd.DataFrame:
    """True skills in standard units for 2022, drifting into 2023 and 2024."""
    links = np.array([[1, .3, 0, 0], [.3, 1, 0, 0], [0, 0, 1, .2], [0, 0, .2, 1]])
    skill = rng.multivariate_normal(np.zeros(4), links, s.players)
    players = {"player_id": [f"P{k:03d}" for k in range(1, s.players + 1)]}
    for year in (2022, 2023, 2024):
        if year > 2022:
            skill = s.year_to_year * skill + np.sqrt(1 - s.year_to_year ** 2) * rng.normal(size=skill.shape)
        for a, area in enumerate(AREAS):
            players[f"z_{area}_{year}"] = skill[:, a]
    return pd.DataFrame(players)


def skill_matrix(players: pd.DataFrame, year: int) -> np.ndarray:
    return players[[f"z_{a}_{year}" for a in AREAS]].to_numpy()


def measure_true_skill(players: pd.DataFrame, courses, year: int, s: Settings, rng) -> np.ndarray:
    """Strokes per round better than the pool's average player, in calm weather.

    Every player plays the same rounds with the same random numbers, so the
    differences between them come from skill alone.
    """
    n_players, rounds = len(players), s.truth_rounds
    picks = rng.integers(0, len(courses), rounds)
    pars = np.concatenate([courses[c][0] for c in picks])
    lengths = np.concatenate([courses[c][1] for c in picks])
    holes = len(pars)
    common = rng.random((holes, MAX_SWINGS, UNIFORMS), dtype=np.float32)
    skill = skill_matrix(players, year)
    balls = Balls(length=np.tile(lengths, n_players), par=np.tile(pars, n_players),
                  skill=np.repeat(skill, holes, axis=0), weather=np.zeros(holes * n_players),
                  green_radius=np.tile(rng.uniform(10, 16, holes), n_players))
    _, strokes = play_holes(balls, np.tile(common, (n_players, 1, 1)))
    per_round = strokes.reshape(n_players, holes).sum(axis=1) / rounds
    return per_round.mean() - per_round


def make_world(settings: Settings | None = None) -> tuple[pd.DataFrame, World]:
    """Generate the tour. Returns the raw shot file and the truth behind it."""
    s = settings or Settings()
    rng = np.random.default_rng(s.seed)
    players = make_players(s, rng)
    n_events = sum(s.events.values())
    two_courses = rng.random(n_events) < s.two_course_events
    courses = make_courses(n_events + two_courses.sum(), rng)

    # True skill each season, in strokes per round
    for year in (2022, 2023, 2024):
        players[f"true_{year}"] = measure_true_skill(players, courses, year, s, rng)
    players["draft_seed"] = seeds_from_skill(players["true_2023"], s.seed_noise, rng)

    # Who plays where: stronger players enter fewer events
    strength = (players["true_2022"] / players["true_2022"].std()).to_numpy()
    entry = 0.85 - 0.5 * expit(2 * strength)

    hole_rows, round_rows, balls = [], [], []
    course_id, event_no = 0, 0
    for year, n in s.events.items():
        start = pd.Timestamp(f"{year}-01-10")
        for e in range(n):
            event_id = f"E{year}_{e + 1:02d}"
            n_courses = 2 if two_courses[event_no] else 1
            event_courses = list(range(course_id, course_id + n_courses))
            course_id += n_courses
            event_no += 1
            field_ = np.flatnonzero(rng.random(s.players) < entry)
            for c, cid in enumerate(event_courses):
                pars, lengths = courses[cid]
                for h in range(18):
                    hole_rows.append((event_id, c + 1, h + 1, pars[h], lengths[h], cid))
            # With two courses, half the field plays each one in rounds 1 and 2
            half = rng.random(len(field_)) < 0.5
            for r in range(1, s.rounds_per_event + 1):
                for c, cid in enumerate(event_courses):
                    who = field_ if n_courses == 1 or r > 2 else field_[half == ((r + c) % 2 == 0)]
                    if c > 0 and r > 2:
                        continue
                    weather = rng.normal(0, s.weather_sd)
                    shift = rng.normal(0, 8, 18).round()  # Tees move a little each round
                    round_rows.append(dict(event_id=event_id, year=year, course_no=c + 1,
                                           round_no=r, players=who, weather=weather, shift=shift,
                                           cid=cid, date=start + pd.Timedelta(days=14 * e)))

    # One ball per player per hole
    n_balls = sum(len(rr["players"]) for rr in round_rows) * 18
    length, par, skill, weather, radius = (np.empty(n_balls) for _ in range(5))
    skill = np.empty((n_balls, 4))
    meta = {k: [] for k in ["event_id", "year", "course_no", "round_no", "hole_no", "player",
                            "cid", "date"]}
    green = rng.uniform(10, 16, len(courses) * 18).reshape(len(courses), 18)
    skills = {year: skill_matrix(players, year) for year in s.events}
    k = 0
    for rr in round_rows:
        pars, lengths = courses[rr["cid"]]
        for p in rr["players"]:
            sl = slice(k, k + 18)
            length[sl] = lengths + rr["shift"]
            par[sl] = pars
            skill[sl] = skills[rr["year"]][p]
            weather[sl] = rr["weather"]
            radius[sl] = green[rr["cid"]]
            for key in ["event_id", "year", "course_no", "round_no", "cid", "date"]:
                meta[key].append(np.repeat(rr[key], 18))
            meta["hole_no"].append(np.arange(1, 19))
            meta["player"].append(np.repeat(p, 18))
            k += 18
    meta = {key: np.concatenate(v) for key, v in meta.items()}
    balls = Balls(length, par.astype(int), skill, weather, radius)
    shots, score = play_holes(balls, rng.random((n_balls, MAX_SWINGS, UNIFORMS), dtype=np.float32))

    raw, lie_codes, copied = _to_file(shots, score, meta, balls, players, courses, s, rng)
    holes = pd.DataFrame(hole_rows, columns=["event_id", "course_no", "hole_no", "par",
                                             "length", "course_id"])
    world = World(s, players, holes.drop(columns="course_id"), lie_codes, copied)
    return raw, world


def seeds_from_skill(skill: pd.Series, noise: float, rng) -> np.ndarray:
    """Rank players by skill plus noise: seed 1 looks best."""
    looks = skill + rng.normal(0, noise * skill.std(), len(skill))
    return (-looks).rank(method="first").astype(int).to_numpy()


def _to_file(shots, score, meta, balls, players, courses, s: Settings, rng):
    """Write the strokes in the shot-file format, with anonymised lie codes and planted problems."""
    codes = rng.permutation(len(LIES)) + 1
    lie_codes = {name: f"LIE_{c}" for name, c in zip(LIES, codes)}
    to_code = np.array(list(lie_codes.values()) + [None], dtype=object)  # -1 -> None

    b = shots["ball"]
    df = pd.DataFrame({
        "player_id": players["player_id"].to_numpy()[meta["player"][b]],
        "draft_seed": players["draft_seed"].to_numpy()[meta["player"][b]],
        "event_id": meta["event_id"][b],
        "event_start_date": meta["date"][b],
        "year": meta["year"][b],
        "course_no": meta["course_no"][b],
        "round_no": meta["round_no"][b],
        "hole_no": meta["hole_no"][b],
        "shot_no": shots["shot_no"],
        "shot_index": 0,
        "lie_before": to_code[shots["lie_before"].astype(int)],
        "lie_after": to_code[shots["lie_after"].astype(int)],
        "club": shots["club"],
        "drop_type": pd.Series(shots["penalty"]).map(
            {"penalty_area": "drop", "out_of_bounds": "stroke_and_distance",
             "lost_ball": "stroke_and_distance"}).to_numpy(),
        "penalty_type": shots["penalty"],
        "yards_before": shots["yards_before"].astype(float),
        "yards_after": shots["yards_after"].astype(float),
    })
    df["event_end_date"] = df["event_start_date"] + pd.Timedelta(days=3)
    df["cid"] = meta["cid"][b]
    hole_key = ["event_id", "player_id", "round_no", "hole_no"]
    df = df.sort_values(hole_key + ["shot_no"], ignore_index=True)

    # Two courses get another course's hole lengths on record for their tee shots
    copied = []
    by_course = df.drop_duplicates(["event_id", "course_no"])
    for donor_offset in (1, 2):
        target = by_course.iloc[[len(by_course) // 3 * donor_offset]]
        event_id, course_no, cid = target[["event_id", "course_no", "cid"]].iloc[0]
        donor = courses[(cid + 7) % len(courses)][1]
        tee = (df["event_id"] == event_id) & (df["course_no"] == course_no) & (df["shot_no"] == 1)
        df.loc[tee, "yards_before"] = donor[df.loc[tee, "hole_no"].to_numpy() - 1]
        copied.append((event_id, int(course_no)))

    # A few holed shots keep a leftover distance
    holed = (df["lie_after"] == lie_codes["holed"]).to_numpy() & (rng.random(len(df)) < 0.002)
    df.loc[holed, "yards_after"] = rng.uniform(0.05, 0.4, holed.sum())

    # Score-only rounds: one row per hole holding the score
    rounds = df.drop_duplicates(["event_id", "player_id", "round_no"])[["event_id", "player_id", "round_no"]]
    score_only = rounds.sample(frac=s.score_only_rounds, random_state=s.seed)
    is_score_only = df.set_index(["event_id", "player_id", "round_no"]).index.isin(
        pd.MultiIndex.from_frame(score_only))
    last = df[is_score_only].groupby(hole_key, as_index=False).agg(
        **{c: (c, "first") for c in df.columns if c not in hole_key + ["shot_no", "lie_after", "yards_after"]},
        shot_no=("shot_no", "max"))
    last = last.assign(lie_after=lie_codes["holed"], yards_after=0.0, club=None,
                       penalty_type=None, drop_type=None, lie_before=lie_codes["tee"])
    df = pd.concat([df[~is_score_only], last]).sort_values(hole_key + ["shot_no"], ignore_index=True)

    # A few holes lose one of their middle shots
    long_holes = df[df["shot_no"] == 4].sample(s.missing_shot_holes, random_state=s.seed)
    df = df.drop(index=long_holes.index - 1)  # Rows are in shot order, so this is shot 3

    df["distance_before_inch"] = (df["yards_before"] * INCHES_PER_YARD).round()
    df["distance_after_inch"] = (df["yards_after"] * INCHES_PER_YARD).round()
    df["distance"] = (df["distance_before_inch"] - df["distance_after_inch"]).abs()
    columns = ["player_id", "draft_seed", "event_id", "event_start_date", "event_end_date", "year",
               "course_no", "round_no", "hole_no", "shot_no", "shot_index", "lie_before",
               "lie_after", "club", "drop_type", "penalty_type", "distance_before_inch",
               "distance_after_inch", "distance"]
    df = df.sort_values(hole_key + ["shot_no"], ignore_index=True)[columns]
    return df, lie_codes, copied
