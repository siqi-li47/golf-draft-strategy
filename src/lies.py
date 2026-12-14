"""Work out what each anonymised LIE_x code means, from how golf works.

A shot file often labels lies with codes only. Each code is decoded by the
same questions, asked of the cleaned `shots` table, in this order:

    1. Holed:        the code almost every hole's last stroke ends in.
    2. Tee:          a code nearly always played as the first shot of a hole.
    3. Penalty lies: a ball that ends here is nearly always followed by a
                     penalty stroke. If the next shot is replayed from the same
                     spot, it's stroke and distance (out of bounds or lost);
                     otherwise it's a penalty area, with a drop nearby.
    4. Green:        the code played from closest to the hole.
    5. Near green:   other codes usually within 40 yards. Played mostly with a
                     wedge: greenside bunker. Otherwise: fringe.
    6. Elsewhere:    ranked by difficulty: average strokes to finish from
                     100-150 yards. The easiest is the fairway, and each other
                     code is named by how much harder it plays. A code that is
                     rarely near the green and plays like rough is a fairway
                     bunker.

Penalty rows are left out of the evidence, because no ball is hit from them.
The models only use each code's group, so a code that is named wrongly still
does little harm if it's placed with codes that play alike.

Use it from a notebook:

    holes, shots, report = clean(raw)
    lies = decode_lies(shots)       # One row per code, with its evidence
    shots = add_lie_groups(shots, lies)
"""

import numpy as np
import pandas as pd

from src.clean import HOLE_KEY

TEE_MIN_FIRST_SHOT = 0.9
PENALTY_MIN_SHARE = 0.8
REPLAY_MIN_SHARE = 0.5
NEAR_GREEN_MAX_YARDS = 40
BUNKER_MIN_WEDGE = 0.8
AWAY_FROM_GREEN_YARDS = 50  # A fairway bunker is rarely closer than this
DIFFICULTY_BAND = (100, 150)
# Extra strokes from 100-150 yards compared with the fairway
LIGHT_ROUGH_MAX = 0.12
ROUGH_MAX = 0.30
HEAVY_MAX = 0.55
CONFIDENCE = [(2000, "high"), (300, "medium"), (0, "low")]  # Swings from the code


def swings_only(shots: pd.DataFrame) -> pd.DataFrame:
    """Keep the rows where a ball was actually hit."""
    return shots[~shots["is_penalty"]]


def final_lie(shots: pd.DataFrame) -> str:
    """The code almost every hole's last stroke ends in."""
    last = shots.groupby(HOLE_KEY).tail(1)
    return last["lie_after"].mode()[0]


def location_table(shots: pd.DataFrame) -> pd.DataFrame:
    """How often each code is played from, and how far it is from the hole."""
    by_lie = swings_only(shots).groupby("lie_before")
    table = pd.DataFrame({
        "shots": by_lie.size(),
        "first_shot_pct": by_lie["shot_no"].apply(lambda s: (s == 1).mean() * 100),
        "yards_p10": by_lie["yards_before"].quantile(0.10),
        "yards_median": by_lie["yards_before"].median(),
        "yards_p90": by_lie["yards_before"].quantile(0.90),
    })
    return table.sort_values("shots", ascending=False).round(1)


def club_table(shots: pd.DataFrame) -> pd.DataFrame:
    """The share of each club played from each code, where the club is known."""
    known = swings_only(shots).dropna(subset=["club"])
    table = pd.crosstab(known["lie_before"], known["club"], normalize="index") * 100
    table.insert(0, "shots_with_club", known.groupby("lie_before").size())
    return table.sort_values("shots_with_club", ascending=False).round(0)


def difficulty_table(shots: pd.DataFrame, bands=(0, 5, 10, 20, 50, 100, 150, 200, 300),
                     min_shots: int = 30) -> pd.DataFrame:
    """Average strokes to finish from each code, by distance band. Sparse cells are blank."""
    played = swings_only(shots)
    played = played.assign(band=pd.cut(played["yards_before"], list(bands), right=False))
    pivot = played.pivot_table(index="lie_before", columns="band", values="strokes_left",
                               aggfunc=["mean", "size"], observed=True)
    return pivot["mean"].where(pivot["size"] >= min_shots).round(2)


def next_event_table(shots: pd.DataFrame) -> pd.DataFrame:
    """What follows a ball ending up in each code: a penalty, and a replay from the same spot."""
    next_row = shots.groupby(HOLE_KEY)[["is_penalty", "lie_after", "yards_after"]].shift(-1)
    balls = shots.assign(next_penalty=next_row["is_penalty"],
                         next_lie=next_row["lie_after"], next_yards=next_row["yards_after"])
    balls = balls[~balls["is_penalty"] & balls["next_penalty"].notna()]
    balls["next_penalty"] = balls["next_penalty"].astype(bool)
    # Replayed: the penalty puts the ball back where this shot was played from
    balls["replay"] = (balls["next_penalty"] & (balls["next_lie"] == balls["lie_before"])
                       & ((balls["next_yards"] - balls["yards_before"]).abs() < 1))
    by_lie = balls.groupby("lie_after")
    table = pd.DataFrame({
        "balls": by_lie.size(),
        "penalty_next_pct": by_lie["next_penalty"].mean() * 100,
        "replay_pct": by_lie["replay"].mean() * 100,
    })
    return table.sort_values("balls", ascending=False).round(1)


def decode_lies(shots: pd.DataFrame) -> pd.DataFrame:
    """Name every code from the evidence. Returns one row per code: group, confidence, evidence."""
    location = location_table(shots)
    clubs = club_table(shots)
    following = next_event_table(shots)
    codes = sorted(set(shots["lie_before"].dropna()) | set(shots["lie_after"].dropna()))
    decided = {}

    holed = final_lie(shots)
    decided[holed] = ("holed", "The last stroke of almost every hole ends here")

    for code in location.index[location["first_shot_pct"] >= TEE_MIN_FIRST_SHOT * 100]:
        decided[code] = ("tee", f"{location.loc[code, 'first_shot_pct']:.1f}% are the first shot of a hole")

    for code, row in following.iterrows():
        if code in decided or row["penalty_next_pct"] < PENALTY_MIN_SHARE * 100:
            continue
        group = "stroke_and_distance" if row["replay_pct"] >= REPLAY_MIN_SHARE * 100 else "penalty_area"
        decided[code] = (group, f"{row['penalty_next_pct']:.1f}% followed by a penalty; "
                                f"{row['replay_pct']:.1f}% replayed from the same spot")

    playable = location.drop(index=[c for c in location.index if c in decided])
    green = playable["yards_median"].idxmin()
    decided[green] = ("green", f"Median {playable.loc[green, 'yards_median']} yd from the hole")
    playable = playable.drop(index=green)

    def wedge_share(code):
        return clubs.loc[code, "Wedge"] / 100 if code in clubs.index and "Wedge" in clubs else 0.0

    near = playable.index[playable["yards_median"] < NEAR_GREEN_MAX_YARDS]
    for code in near:
        wedge = wedge_share(code)
        group = "greenside_bunker" if wedge >= BUNKER_MIN_WEDGE else "fringe"
        decided[code] = (group, f"Median {playable.loc[code, 'yards_median']} yd; {wedge:.0%} wedge")

    low, high = DIFFICULTY_BAND
    played = swings_only(shots)
    in_band = played[(played["yards_before"] >= low) & (played["yards_before"] < high)]
    strokes = in_band.groupby("lie_before")["strokes_left"].mean()
    rest = [c for c in playable.index if c not in decided and c in strokes.index]
    if rest:
        reference = strokes[rest].idxmin()
        for code in rest:
            extra = strokes[code] - strokes[reference]
            away = playable.loc[code, "yards_p10"] >= AWAY_FROM_GREEN_YARDS
            if code == reference:
                group = "fairway"
            elif extra < LIGHT_ROUGH_MAX:
                group = "light_rough"
            elif away and extra < HEAVY_MAX:
                group = "fairway_bunker"
            elif extra < ROUGH_MAX:
                group = "rough"
            elif extra < HEAVY_MAX:
                group = "heavy_rough"
            else:
                group = "recovery"
            decided[code] = (group, f"{strokes[code]:.2f} strokes from {low}-{high} yd, "
                                    f"{extra:+.2f} vs the fairway; 10% within {playable.loc[code, 'yards_p10']} yd")

    for code in codes:  # Too rare to place: treat as rough
        decided.setdefault(code, ("rough", "Too few shots to compare"))

    swings = swings_only(shots)["lie_before"].value_counts()
    rows = []
    for code in codes:
        group, evidence = decided[code]
        n = int(swings.get(code, 0))
        confidence = next(label for limit, label in CONFIDENCE if n >= limit)
        if group in ("holed", "stroke_and_distance", "penalty_area"):
            confidence = "high"  # Decided by what happens, not by how many shots are hit from it
        rows.append((code, group, n, confidence, evidence))
    table = pd.DataFrame(rows, columns=["code", "group", "swings", "confidence", "evidence"])
    return table.set_index("code").sort_values("swings", ascending=False)


def add_lie_groups(shots: pd.DataFrame, lies: pd.DataFrame) -> pd.DataFrame:
    """Add the group for each shot's start and end. Stops on a code the table doesn't know."""
    codes = set(shots["lie_before"].dropna()) | set(shots["lie_after"].dropna())
    unknown = codes - set(lies.index)
    if unknown:
        raise ValueError(f"Lie codes missing from the decoded table: {sorted(unknown)}")
    return shots.assign(
        group_before=shots["lie_before"].map(lies["group"]),
        group_after=shots["lie_after"].map(lies["group"]),
    )
