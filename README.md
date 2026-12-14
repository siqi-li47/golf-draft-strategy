# Drafting a team golf league from shot-level data

How should a team draft in a league where players come with a seed but the seed is only
a rough guide to skill? This project rates golfers from shot-by-shot data and uses
those ratings to draft. Then it checks every step against a known truth.

Everything runs on a **synthetic tour**: a simulated two-season tour built from plain
golf assumptions. That makes it possible to ask, at every step, "did the method find
what was really there?" Real shot data can't answer that, because nobody knows a
player's true skill.

## The league

A made-up league, used to give the ratings a job:

- **8 teams** fill **10-player rosters** in a **snake draft** (the order reverses each round).
- **Seed caps:** at most 2 players from the top 10 seeds, 4 from the top 20, 6 from the
  top 30, 8 from the top 40 and 10 from the top 50.
- **Fixtures:** two teams meet in five **alternate-shot** sub-matches. Partners share
  one ball, one teeing off on odd holes and the other on even holes, then taking turns.
- **Scoring:** each sub-match is 18 holes of **match play**. Win 1, halve 0.5; the first
  team to 3 points wins the fixture, and 2.5–2.5 is a draw.

A team's **fixture value** is P(win) + ½ P(draw). An average team scores 0.5.

## Results

All figures come from [`analysis.ipynb`](analysis.ipynb), which runs from scratch in
a few minutes. The truth is known, so these are tests of the method, not findings
about golf: how large each edge is depends on the settings of the simulated world.

**The data steps recover what was planted**

| Step | Planted | Found |
|---|---|---|
| Cleaning | 2 courses with hole lengths copied from another course, plus score-only rounds, missing shots and stray values | Both courses flagged, no others; every other problem counted in a report |
| Lie codes | 14 anonymised codes (`LIE_1` to `LIE_14`) | All 14 decoded from evidence alone |
| Par (not in the file) | 882 holes | 99.7% right; the 3 misses are borderline holes |

**Ratings rank players better than the seeds**

| | Ratings | Seeds |
|---|---|---|
| Rank correlation with true skill, next season | 0.83 | 0.56 |
| Fit on 2022 only, predict 2023 results (the test real data allows) | 0.74 (95%: 0.64–0.82) | 0.59 (0.45–0.69) |

**Drafting by rating wins more fixtures** (8 pick positions × 40 drafts, played on true skill)

| Opponents | Draft plan | Best rating | By seed |
|---|---|---|---|
| All draft by seed | **0.64** | 0.59 | 0.50 |
| Half draft by rating | 0.57 | 0.55 | 0.45 |
| All draft by rating | 0.53 | 0.50 | 0.35 |

- **Out of sample:** drafted on 2022 ratings and played on 2023 results, the draft plan
  scores 0.61 against 0.50 for drafting by seed.
- **The estimate from our own ratings is too hopeful.** Played on skills drawn around the
  ratings, the draft plan looked like 0.71; on true skill it scored 0.64.
- **The edge depends on how good the seeds are:** +0.18 with very noisy seeds, +0.14 at
  this tour's setting, and −0.04 with exact seeds, which then beat the ratings.
- **Pairing doesn't matter:** stacked, balanced and random pairs score within 0.003 of each
  other, whether pairs are valued quickly or played hole by hole.

## Method

```
raw shots → clean → decode lies → infer par → strokes gained → ratings → pair model → draft → evaluate
```

1. **Clean** ([`clean.py`](src/clean.py)): checks the raw file and never changes it. It builds a
   `holes` table (one score per hole) and a `shots` table (holes with every stroke). It
   reports each check and what it found, including courses whose recorded lengths would
   need impossible tee shots.
2. **Decode lies** ([`lies.py`](src/lies.py)): names each anonymised code from how golf works.
   - **Holed:** the code that ends every hole.
   - **Tee:** almost always the first shot.
   - **Penalty lies:** followed by a penalty stroke; a replay from the same spot means
     out of bounds or lost, otherwise a penalty area.
   - **Green:** played from closest to the hole.
   - **Bunker or fringe:** other codes near the green, split by how often a wedge is used.
   - **The rest:** ranked by how hard they play from 100–150 yards.
3. **Par** ([`par.py`](src/par.py)): two of three signals must agree: length, average score,
   and how often players reach the green in one or two shots. Length alone isn't trusted,
   because recorded lengths can be wrong.
4. **Strokes gained** ([`strokes_gained.py`](src/strokes_gained.py)):
   - Expected strokes to finish, by lie group and distance, is fitted as a curve that
     never falls with distance (isotonic regression).
   - Each shot gains expected before − expected after − strokes used, and is credited to
     one area: off the tee, approach, around the green or putting.
5. **Ratings** ([`ratings.py`](src/ratings.py)): for each area, round result = player skill +
   round difficulty (two-way fixed effects), so a player is compared with whoever played
   the same course that day. Each skill is then shrunk towards average by how much
   evidence there is (empirical Bayes), which also gives its uncertainty.
6. **Pair model** ([`pairs.py`](src/pairs.py)):
   - **Who hits what:** measures how a hole's shots split between the tee player and her
     partner.
   - **A pair's advantage:** adds up each player's area ratings for the shots she hits.
   - **Hole scores:** the field's score distribution, tilted to match that advantage.
     Scores stay whole numbers, so halved holes happen naturally.
7. **Draft** ([`draft.py`](src/draft.py)): the snake order, the caps, and three strategies:
   - **By seed:** what the opponents do.
   - **Best rating:** take the highest-rated player allowed.
   - **Draft plan:** simulate the opponents to the end of the draft, plan all our remaining
     picks (each player at our last pick before she's likely gone, within the caps), and
     take the player that gives the best plan.
8. **Evaluate** ([`evaluate.py`](src/evaluate.py)): for each pick position, run many drafts,
   then play a season against every other team with random pairs and order on both sides.
   Five sub-matches combine exactly into fixture chances.

The rules engine ([`rules.py`](src/rules.py)) scores holes, sub-matches and fixtures exactly
as the league's rules say, and the faster models are tested against it.

**The synthetic tour** ([`synthetic.py`](src/synthetic.py)):
- **Players:** 105, each with a skill in the four areas that drifts between seasons.
  Stronger players enter fewer events.
- **Shots:** each moves the ball between lies by simple rules: how far a player can hit
  from each lie, how close a shot finishes, and what can go wrong.
- **Weather:** each round on each course has its own conditions.
- **Seeds:** last season's true skill plus noise. The noise is a setting.
- **True skill:** each player plays the same calm rounds with the same random numbers, so
  true skills are measured on equal terms.

None of it is fitted to a real data set.

## Checks behind each modelling choice

Every number here is computed in the notebook.

| Choice | Check | Result |
|---|---|---|
| Fit everything on one season before predicting the next | Par, expected strokes and ratings refitted on 2022 alone | Ratings still beat the seeds and raw averages (0.74 vs 0.59) |
| Shrink ratings | Error with the skill spread scaled ×0.25 to ×4 | Nearly flat; the fitted amount is about right |
| Add the four areas' uncertainties as independent | Correlation of a player's luck between areas in a round | All under 0.03 |
| A pair plays like two players in turns | How often holes are halved, model vs data | 46.8% vs 48.4% |
| Pair value is the average of the players | Pairing choices played hole by hole with the full model | Same as the quick model, within 0.003 |
| Judge drafts on truth, not on our ratings | Same drafts played both ways | Our own ratings overstate the edge (0.71 vs 0.64) |

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python -m pytest
```

```bash
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

The tests take about 20 seconds. The last command reruns `analysis.ipynb` and saves its outputs, in a few minutes; or open it in Jupyter and run all cells. Seeds are fixed, so a rerun gives the same numbers. Built with Python 3.12.

```
src/       pipeline steps, one module each, plus synthetic.py and pipeline.py
tests/     about 140 tests; most use small hand-built cases with known answers
analysis.ipynb
```

## Limits

- **The world is simpler than golf.** Skills add up, partners don't affect each other, and
  weather affects everyone in a round alike. Methods that work here may do worse on a real
  tour; this shows they can find a planted answer, not that they always will.
- **The size of every edge is a setting.** The draft edge comes from noisy seeds, so its size
  follows the seed noise chosen. The sweep in the notebook shows the whole range.
- **Opponents are simple.** They draft by seed with some randomness, and the draft plan
  assumes they always will. Against teams that also use data, the edge shrinks, as the
  scenarios show.
- **Pair chemistry, form and injuries are left out.**
