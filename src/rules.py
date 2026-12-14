"""The league's rules: who hits each shot, and how holes become match and fixture results.

This is a scorekeeper, not a simulation. Given the strokes each pair took on each
hole, it applies the league's rules and returns the result. Nothing is random.

    Shot order:  one partner tees off on odd holes, the other on even holes, then
                 they alternate. This resets every hole, whoever holed out last.
                 Penalty strokes count towards the score but don't change whose
                 turn it is (assumption, in line with the Rules of Golf).
    Hole:        fewer strokes wins the hole; equal strokes halves it.
    Sub-match:   18 holes, ending early once one pair leads by more holes than
                 are left ("3 & 2"). Otherwise "1 Up", "2 Up" or "Halved".
    Fixture:     5 sub-matches, all starting together. Win 1, draw 0.5, loss 0.
                 The fixture ends as soon as a team reaches 3.0 points, so
                 2.5-2.5 is a draw.

Results are always from team A's point of view.
"""

from dataclasses import dataclass

HOLES = 18
SUB_MATCHES = 5
POINTS = {"win": 1.0, "draw": 0.5, "loss": 0.0}
POINTS_TO_WIN = 3.0


def shot_player(hole_no: int, swing_no: int) -> int:
    """Return which partner plays a swing: 0 tees off on odd holes, 1 on even holes.

    `swing_no` counts swings only, starting at 1. Penalty strokes are left out,
    because they don't change whose turn it is.
    """
    tee_player = 0 if hole_no % 2 == 1 else 1
    return (tee_player + swing_no - 1) % 2


def hole_result(a_strokes: int, b_strokes: int) -> int:
    """Return +1 if pair A wins the hole, -1 if pair B wins it, 0 if halved."""
    return int(a_strokes < b_strokes) - int(a_strokes > b_strokes)


def running_score(a_scores: list[int], b_scores: list[int]) -> list[int]:
    """Return pair A's lead after each hole, playing every hole given."""
    lead, leads = 0, []
    for a, b in zip(a_scores, b_scores, strict=True):
        lead += hole_result(a, b)
        leads.append(lead)
    return leads


@dataclass(frozen=True)
class SubMatch:
    result: str  # "win", "draw" or "loss" for pair A
    lead: int  # pair A's lead when the match ended
    holes_played: int
    label: str  # e.g. "3 & 2", "1 Up", "Halved"


def play_sub_match(a_scores: list[int], b_scores: list[int]) -> SubMatch:
    """Score an 18-hole sub-match, stopping once the result can't change."""
    if len(a_scores) != HOLES or len(b_scores) != HOLES:
        raise ValueError(f"A sub-match needs {HOLES} hole scores for each pair.")

    for holes_played, lead in enumerate(running_score(a_scores, b_scores), start=1):
        holes_left = HOLES - holes_played
        if abs(lead) > holes_left:
            break

    result = "win" if lead > 0 else "loss" if lead < 0 else "draw"
    if lead == 0:
        label = "Halved"
    elif holes_left > 0:
        label = f"{abs(lead)} & {holes_left}"
    else:
        label = f"{abs(lead)} Up"
    return SubMatch(result, lead, holes_played, label)


@dataclass(frozen=True)
class Fixture:
    result: str  # "win", "draw" or "loss" for team A
    a_points: float  # points when the fixture ended, so unfinished matches don't count
    b_points: float


def score_fixture(sub_matches: list[SubMatch]) -> Fixture:
    """Add up fixture points as sub-matches finish, ending once a team reaches 3.0.

    All sub-matches start together, so they finish in order of holes played.
    """
    if len(sub_matches) != SUB_MATCHES:
        raise ValueError(f"A fixture has {SUB_MATCHES} sub-matches.")

    a_points = b_points = 0.0
    for hole in sorted({m.holes_played for m in sub_matches}):
        for match in (m for m in sub_matches if m.holes_played == hole):
            a_points += POINTS[match.result]
            b_points += 1.0 - POINTS[match.result]
        if max(a_points, b_points) >= POINTS_TO_WIN:
            break

    result = "win" if a_points > b_points else "loss" if a_points < b_points else "draw"
    return Fixture(result, a_points, b_points)


def play_fixture(a_lineup: list[list[int]], b_lineup: list[list[int]]) -> Fixture:
    """Score a fixture from each team's hole scores, pair 1 against pair 1 and so on."""
    sub_matches = [play_sub_match(a, b) for a, b in zip(a_lineup, b_lineup, strict=True)]
    return score_fixture(sub_matches)
