"""Check the raw shot file, then turn it into two clean tables, without changing it.

    report: every check made on the raw file, what it found, and what was done.
    holes:  one row per hole played, with its score.
    shots:  one row per stroke, on holes where every stroke has a row.

Nothing here depends on what the lie codes mean.

Use it from a notebook:

    holes, shots, report = clean(raw)
"""

import pandas as pd

INCHES_PER_YARD = 36

ROUND_KEY = ["event_id", "player_id", "round_no"]  # One player's round
HOLE_KEY = ROUND_KEY + ["hole_no"]  # One hole played by one player
COURSE_KEY = ["event_id", "course_no"]  # One course at one event

# A course's hole lengths look wrong if many tee shots would have had to travel
# further than anyone hits. A handful can happen through recording slips, so a
# course is only flagged when it has many.
IMPOSSIBLE_TEE_SHOT_YARDS = 400
SUSPECT_COURSE_MIN_SHOTS = 50


def suspect_courses(raw: pd.DataFrame) -> pd.MultiIndex:
    """Find courses where many tee shots appear to travel over 400 yards."""
    tee_shots = raw[(raw["shot_no"] == 1) & raw["penalty_type"].isna()]
    gained = tee_shots["yards_before"] - tee_shots["yards_after"]
    impossible = tee_shots[gained > IMPOSSIBLE_TEE_SHOT_YARDS].groupby(COURSE_KEY).size()
    return impossible[impossible > SUSPECT_COURSE_MIN_SHOTS].index


def cleaning_report(raw: pd.DataFrame, suspect: pd.MultiIndex) -> pd.DataFrame:
    """List every check made on the raw file, what it found, and what was done.

    "Size" rows give the scale of the data.
    "Check" rows are rules the data must follow for the file to make sense, so each
    should find 0.
    "Issue" rows count things found that need handling, and say how each is handled.
    """
    by_round = raw.groupby(ROUND_KEY)
    by_hole = raw.groupby(HOLE_KEY)["shot_no"]
    is_last = raw["shot_no"] == by_hole.transform("max")
    is_penalty = raw["penalty_type"].notna()
    final_lie = raw.loc[is_last, "lie_after"]

    first_shot = by_hole.min()
    rows_per_hole = by_hole.size()
    score = by_hole.max()
    score_only = first_shot != 1
    missing_shot = ~score_only & (rows_per_hole != score)

    rows = [
        ("Size", "Raw rows", len(raw), "Rows in the file"),
        ("Size", "Holes played", by_hole.ngroups, "All kept in `holes` with a score"),
        ("Size", "Rows in `shots`", rows_per_hole[rows_per_hole == score].sum(),
         "Strokes on holes with all their shots"),

        ("Check", "Two rows with the same hole and shot_no",
         raw.duplicated(HOLE_KEY + ["shot_no"]).sum(), "None expected"),
        ("Check", "Rounds without exactly 18 holes",
         (by_round["hole_no"].nunique() != 18).sum(), "None expected"),
        ("Check", "Players with more than one seed",
         (raw.groupby("player_id")["draft_seed"].nunique() != 1).sum(), "None expected"),
        ("Check", "Seeds shared by more than one player",
         (raw.groupby("draft_seed")["player_id"].nunique() != 1).sum(), "None expected"),
        ("Check", "Rounds played on more than one course",
         (by_round["course_no"].nunique() != 1).sum(), "None expected"),
        ("Check", "Holes not ending in the usual final lie code",
         (final_lie != final_lie.mode()[0]).sum(), "None expected"),
        ("Check", "Holes ending on a penalty stroke",
         (is_last & is_penalty).sum(), "None expected"),
        ("Check", "Normal shots with a blank lie or starting distance",
         (~is_penalty & raw[["lie_before", "lie_after", "yards_before"]].isna().any(axis=1)).sum(),
         "None expected"),
        ("Check", "Negative distances",
         (raw[["yards_before", "yards_after"]] < 0).any(axis=1).sum(), "None expected"),

        ("Issue", "Score-only holes: one row holding the score",
         score_only.sum(), "Score kept, left out of `shots`"),
        ("Issue", "Holes with a missing shot",
         missing_shot.sum(), "Score kept, left out of `shots`"),
        ("Issue", "Different values in shot_index",
         raw["shot_index"].nunique(), "Always 0, so dropped; rows sorted by shot_no"),
        ("Issue", "Penalty strokes",
         is_penalty.sum(), "Kept and flagged with `is_penalty`"),
        ("Issue", "Penalty strokes with a recorded lie_before",
         (is_penalty & raw["lie_before"].notna()).sum(),
         "Penalties found from penalty_type, not from a blank lie"),
        ("Issue", "Final shots with a leftover distance",
         (is_last & (raw["yards_after"] > 0)).sum(), "Set to 0"),
        ("Issue", "Blank yards_after",
         raw["yards_after"].isna().sum(), "Left blank"),
        ("Issue", "Blank club",
         raw["club"].isna().sum(), "Left blank"),
        ("Issue", "Starting distance of 0",
         (raw["yards_before"] == 0).sum(), "Kept"),
        ("Issue", "Distance 0 but not the final shot",
         (~is_last & (raw["yards_after"] == 0)).sum(), "Kept"),
        ("Issue", "Courses where many tee shots travel over 400 yards",
         len(suspect), "Hole lengths look wrong: tee shots flagged with `suspect_length`"),
    ]
    return pd.DataFrame(rows, columns=["type", "item", "count", "action"])


def build_holes(raw: pd.DataFrame) -> pd.DataFrame:
    """Make one row per hole played, with its score and whether its shots are complete."""
    holes = raw.groupby(HOLE_KEY, as_index=False).agg(
        score=("shot_no", "max"),
        rows=("shot_no", "size"),
        course_no=("course_no", "first"),
        year=("year", "first"),
        draft_seed=("draft_seed", "first"),
        tee_yards=("yards_before", "first"),
    )
    # Every stroke should have its own row, so a score of 4 needs 4 rows
    holes["has_all_shots"] = holes["rows"] == holes["score"]
    return holes.drop(columns=["rows"])


def build_shots(raw: pd.DataFrame, holes: pd.DataFrame, suspect: pd.MultiIndex) -> pd.DataFrame:
    """Keep holes with all their shots and add the columns later steps need."""
    complete = holes.loc[holes["has_all_shots"], HOLE_KEY + ["score"]]
    shots = raw.merge(complete, on=HOLE_KEY)

    # A penalty counts towards the score, but nobody swings a club
    shots["is_penalty"] = shots["penalty_type"].notna()
    shots["strokes_left"] = shots["score"] - shots["shot_no"] + 1

    # The last stroke of a hole goes in, whatever distance was recorded
    shots.loc[shots["strokes_left"] == 1, "yards_after"] = 0.0

    # On courses whose lengths look wrong, the tee shot starts at a wrong distance.
    # Later shots start from where the ball was measured, so they're fine.
    on_suspect_course = shots.set_index(COURSE_KEY).index.isin(suspect)
    shots["suspect_length"] = (shots["shot_no"] == 1) & on_suspect_course

    # shot_index is always 0, so it tells us nothing
    return shots.drop(columns=["shot_index", "score"])


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Check the raw file, then build the clean tables. Returns holes, shots and report."""
    raw = raw.sort_values(HOLE_KEY + ["shot_no"], ignore_index=True)

    # Convert distances to yards once, so every later step uses yards
    raw["yards_before"] = raw["distance_before_inch"] / INCHES_PER_YARD
    raw["yards_after"] = raw["distance_after_inch"] / INCHES_PER_YARD
    # `distance` (how far the ball travelled) isn't used by any later step
    raw = raw.drop(columns=["distance_before_inch", "distance_after_inch", "distance"])

    suspect = suspect_courses(raw)
    report = cleaning_report(raw, suspect)
    holes = build_holes(raw)
    shots = build_shots(raw, holes, suspect)
    return holes, shots, report
