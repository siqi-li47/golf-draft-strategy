"""Run every step from the raw shot file to player ratings, in order.

Keeping the whole chain in one function means it can be refitted on any part
of the data. The 2022 -> 2023 checks refit everything, par and the expected
strokes curves included, on 2022 alone, so nothing from 2023 leaks in.

Use it from a notebook:

    fit = run(raw)                          # Everything
    fit_2022 = run(raw[raw["year"] == 2022])
"""

from dataclasses import dataclass

import pandas as pd

from src.clean import clean
from src.lies import add_lie_groups, decode_lies
from src.par import infer_par
from src.ratings import player_ratings, round_totals
from src.strokes_gained import strokes_gained


@dataclass
class Fit:
    holes: pd.DataFrame
    shots: pd.DataFrame
    report: pd.DataFrame
    lies: pd.DataFrame
    pars: pd.DataFrame
    sg: pd.DataFrame
    rounds: pd.DataFrame
    ratings: pd.DataFrame


def run(raw: pd.DataFrame) -> Fit:
    """Clean, decode lies, infer par, measure strokes gained and rate every player."""
    holes, shots, report = clean(raw)
    lies = decode_lies(shots)
    shots = add_lie_groups(shots, lies)
    pars = infer_par(holes, shots)
    sg = strokes_gained(shots, pars)
    rounds = round_totals(sg)
    return Fit(holes, shots, report, lies, pars, sg, rounds, player_ratings(rounds))
