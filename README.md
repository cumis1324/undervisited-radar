# Undervisited Radar — breakout forecaster

Ranks the games in a Roblox snapshot most likely to break out: the eligible games
(total visits under 25,000) expected to reach 100,000 visits within the 30 days after
the snapshot.

## How it runs

`main.py` (Python 3, standard library only) reads the first snapshot in the input
directory (`/input/<id>.in`, or `$MAKEFUN_INPUT_DIR`), scores every eligible game, and
writes `{"ranked": [...]}` — at most 10 game ids, likeliest first — to the output
directory (`/output/<id>.out`, or `$MAKEFUN_OUTPUT_DIR`). It is deterministic and
answers one snapshot in well under the 2-second cap.

## The model

`model.json` holds a gradient-boosted tree ensemble (three seeds averaged, 350 depth-3
trees each) fitted offline on the twelve public practice snapshots. Each game is
described by 28 features: its recent daily level and within-week percentiles,
log-growth slopes over the full window and recent segments plus acceleration, staying
power (favorites share × session length), spike-versus-sustained shape, leading zero
days (new launches), the growth still needed to reach 100k, and the platform-wide drift
of established games — the median second-week/first-week visit ratio, which betrays
whether the week is viral, quiet, or dead.

## Pick policy

- Dead week (drift < 0.90 and total breakout-probability mass < 1.2): answer with the
  empty list.
- Live week: every game scored at probability ≥ 0.08, at least 3 and at most 10 picks.
- Quiet-week rescue: a lone standout far above the rest of the top 10 still earns a
  short list even below the usual threshold.

## make.fun context

Built as an entry for the make.fun bounty **"Undervisited Radar: Rank the Next Roblox
Breakout"** (December 2026, $100 prize pool, 15 paid places). The entry was built by an
AI coding agent and submitted. Honest result: in the development round it ranked
2,638th of 6,338 entries (thousands of entries tied at the same score), far outside the
15 paid places, and the final phase finished with its ranking still blind — not yet
published — when this repository was uploaded. The competition closed on 7 December
2026. The code and model in this repo are exactly what was entered.
