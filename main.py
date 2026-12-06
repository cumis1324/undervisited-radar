"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from the input directory, scores every eligible
game (visits < 25,000) with a gradient-boosted tree ensemble fitted
offline on the twelve public practice snapshots (shipped alongside as
model.json), and writes the ranked picks as {"ranked": [...]} to the
output directory.

What the model leans on, per the practice data: the recent daily
level and its percentile inside the week's own field, the log-growth
slope over the full 14-day window and over its recent segments,
staying power (favorites share times session length), the
spike-versus-sustained shape of the daily curve (a one-day spike that
fades is a trap), how much growth a game still needs to reach
100,000 visits, and the platform-wide drift of established games,
which betrays the kind of week it is: viral weeks drift up, dead
weeks drift down.

Pick policy, tuned on the practice snapshots: in a dead week
(platform drift low and the whole field's breakout probability mass
small) answer with the empty list; in a live week take every game the
model puts at probability >= 0.08, at least 3 and at most 10, with a
rescue that still backs a lone standout in a quiet week.
"""
import bisect
import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX = 25000
TARGET = 100000
PROB_THRESHOLD = 0.08
MIN_PICKS = 3
MAX_PICKS = 10
DEAD_DRIFT = 0.90
DEAD_MASS = 1.2


def _slope(ys, m):
    """Least-squares slope of the last m log1p daily counts."""
    yy = ys[-m:]
    mx = (m - 1) / 2.0
    my = sum(yy) / m
    sxx = sum((x - mx) ** 2 for x in range(m))
    if sxx == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in enumerate(yy)) / sxx


def platform_drift(games):
    """Median second-week/first-week visit ratio of established games."""
    ratios = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            dv = g["daily_visits"]
            ratios.append((sum(dv[-7:]) + 1) / (sum(dv[:7]) + 1))
    return statistics.median(ratios) if ratios else 1.0


def make_context(games):
    """Sorted eligible-field arrays used for within-week percentiles."""
    last3, slopes, quality, last = [], [], [], []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        dv = g["daily_visits"]
        ys = [math.log1p(v) for v in dv]
        last3.append(sum(dv[-3:]) / 3.0)
        slopes.append(_slope(ys, len(dv)))
        quality.append(g["favorites"] / max(g["visits"], 1) * g["avg_session_min"])
        last.append(dv[-1])
    return (sorted(last3), sorted(slopes), sorted(quality), sorted(last))


def _pct(sorted_vals, v):
    if not sorted_vals:
        return 0.5
    return bisect.bisect_right(sorted_vals, v) / len(sorted_vals)


def game_features(g, drift, ctx):
    dv = g["daily_visits"]
    n = len(dv)
    ys = [math.log1p(v) for v in dv]
    s14 = _slope(ys, n)
    s7 = _slope(ys, min(7, n))
    s5 = _slope(ys, min(5, n))
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / min(7, n)
    tot = sum(dv)
    mean = tot / n
    var = sum((v - mean) ** 2 for v in dv) / n
    lead0 = 0
    for v in dv:
        if v == 0:
            lead0 += 1
        else:
            break
    fav = g["favorites"] / max(g["visits"], 1)
    sess = g["avg_session_min"]
    prior3 = sum(dv[-4:-1]) / 3.0 if n >= 4 else mean
    need_rate = (TARGET - g["visits"]) / 30.0
    return [
        math.log1p(g["visits"]),
        math.log1p(dv[-1]),
        math.log1p(last3),
        math.log1p(last7),
        s14,
        s7,
        s5,
        s5 - s14,
        fav,
        sess,
        fav * sess,
        math.log1p(g["days_since_release"]),
        1.0 if g["days_since_release"] <= 14 else 0.0,
        1.0 if g["days_since_release"] <= 3 else 0.0,
        dv[-1] / (prior3 + 1),
        dv[-1] / (tot + 1),
        sum(dv[-3:]) / (tot + 1),
        max(dv) / (dv[-1] + 1),
        math.sqrt(var) / max(mean, 1),
        float(lead0),
        drift,
        math.log((need_rate + 1) / (last3 + 1)),
        math.log1p(last3) * fav * 100,
        s14 * math.log1p(last3),
        _pct(ctx[0], last3),
        _pct(ctx[1], s14),
        _pct(ctx[2], fav * sess),
        _pct(ctx[3], dv[-1]),
    ]


def _tree_value(node, x):
    while "v" not in node:
        node = node["l"] if x[node["f"]] <= node["t"] else node["r"]
    return node["v"]


def model_probability(model, x):
    f = model["base"]
    for tree in model["trees"]:
        f += model["lr"] * _tree_value(tree, x)
    f = max(min(f, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-f))


def choose_picks(scored, drift):
    """scored: (probability, id) pairs, best first."""
    if not scored:
        return []
    probs = [p for p, _ in scored]
    if drift < DEAD_DRIFT and sum(probs) < DEAD_MASS:
        return []
    if probs[0] < PROB_THRESHOLD:
        # Quiet-week rescue: on a live week a lone standout whose
        # probability dwarfs the rest of the top 10 is still worth a
        # short list, even when it sits under the usual threshold.
        top = probs[:10]
        mid = top[len(top) // 2]
        if drift >= DEAD_DRIFT and probs[0] >= 0.04 and probs[0] >= 2.5 * mid:
            return [gid for _, gid in scored[:MIN_PICKS]]
        return []
    k = sum(1 for p in probs if p >= PROB_THRESHOLD)
    k = max(min(k, MAX_PICKS), MIN_PICKS)
    return [gid for _, gid in scored[:k]]


def rank_snapshot(games, models):
    drift = platform_drift(games)
    ctx = make_context(games)
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        x = game_features(g, drift, ctx)
        p = sum(model_probability(m, x) for m in models) / len(models)
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return choose_picks(scored, drift)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model.json"), encoding="utf-8") as fh:
        models = json.load(fh)["models"]
    os.makedirs(out_dir, exist_ok=True)
    # The harness mounts one case at a time, but answer every snapshot
    # present so a combined mount is handled too; the model loads once.
    for name in names:
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = rank_snapshot(snap["games"], models)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    sys.exit(main())
