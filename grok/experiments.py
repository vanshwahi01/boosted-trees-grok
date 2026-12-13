"""Every experiment: which model it runs, and on which settings.

Each experiment is a function returning a list of settings dicts ("cells"); every cell is one run.
Run them with run.py, by name or by group.

Decision rules are written here before an experiment's full run and committed first.

Pilot rules, fixed before the first full run:
  jump        first round with test accuracy above 0.9; a run that reaches it is solved
  grokking    training accuracy reaches 0.99 at least 50 rounds before the jump
  luck        jump rounds at k=4, d=31, n=3000 have a coefficient of variation of at least 0.8
  build-up    that coefficient is at most 0.5; values in between are called inconclusive

Reweighted-forest rules, fixed before its full run:
  baseline    at k=4, d=31, n=3000 it solves at least 8 of 10 runs, and shuffled labels stay at or below 55%
  main        it also solves at least 3 more runs than boosting with 4000 rounds at k=5, d=31, n=10000 or at
              k=4, d=63, n=10000, or scores at least 10 points higher than boosting at 2% or 10% label flips
  otherwise   related work only

E1 rules, fixed on 2026-12-14 before the full run. Main setting, runs that solve within 3000 rounds:
  progress   The plateau midpoint is halfway between the round training accuracy reaches 99% and the jump
             (runs with fewer than 20 plateau rounds are left out). A run shows hidden progress if its parity
             alignment there is above the 99th percentile of the shuffled-label runs at the same round.
             Visible build-up if at least 80% of runs show it, no visible build-up if at most 20% do, mixed otherwise.
  restart    Per seed, r = rounds to the jump after restarting on fresh data, warm / fresh (runs that never jump
             count as 3000). Build-up if all three hold: at the 50% stop the bootstrap 95% interval of the median
             log r lies below log 0.9; warm also needs fewer rounds than shuffled_warm at that stop (one-sided
             Wilcoxon, p < 0.01); and log r falls as the stop moves later (Spearman over all warm runs, negative,
             p < 0.01). Luck if at both the 50% and 75% stops that interval lies above log 0.9. Inconclusive otherwise.
  removal    At the jump round, split the model's parity coefficient (mean of raw score x parity sign on test
             data, which adds up over trees) into each tree's share. One lucky tree if the median share of the
             largest single tree is at least 0.5. Stored progress if the median share of the plateau trees (from
             the round training accuracy reaches 99% to 50 rounds before the jump) is at least 0.5 and the median
             share of the largest single tree is at most 0.1. Mixed otherwise. Runs without plateau trees are left out.
"""
import json
import os
from pathlib import Path

from .models import run_boost, run_lib, run_mlp, run_other, run_progress, run_restart, run_reweight

RUNS = Path(os.environ.get("GROK_RUNS", "runs"))  # where experiments that build on earlier results read them

EXPERIMENTS = {}  # name -> (runner, function returning the cells)
GROUPS = {}  # group -> experiment names


def experiment(group, runner):
    def register(fn):
        EXPERIMENTS[fn.__name__] = (runner, fn)
        GROUPS.setdefault(group, []).append(fn.__name__)
        return fn
    return register


# ---------------------------------------------------------------- pilot (proposal, Nov 2026)

@experiment("pilot", run_boost)
def timing():
    """60 runs at the main setting, 2000 rounds: how often and when the jump happens."""
    return [dict(arm="timing", d=31, k=4, n=3000, seed=s, rounds=2000) for s in range(60)]


@experiment("pilot", run_boost)
def grid():
    """Hidden bits k=2..6 by training size n, 31 inputs, 1000 rounds."""
    return [dict(arm="grid", d=31, k=k, n=n, seed=s, rounds=1000) for k in (2, 3, 4, 5, 6) for n in (1000, 3000, 10000) for s in range(10)]


@experiment("pilot", run_boost)
def scale():
    """Number of inputs d by hidden bits k, 10000 examples, 1000 rounds."""
    return [dict(arm="scale", d=d, k=k, n=10000, seed=s, rounds=1000) for d in (15, 63, 127) for k in (2, 3, 4) for s in range(5)]


@experiment("pilot", run_boost)
def knobs():
    """Tree size, learning rate, leaf size, label noise and shuffled labels at the main setting, one at a time."""
    base = dict(d=31, k=4, n=3000, rounds=1000)
    sweeps = dict(max_leaf_nodes=(4, 8, 16, 63), learning_rate=(0.03, 0.3), min_samples_leaf=(5, 100, 400), max_depth=(2, 3, 4, 6))
    out = [dict(base, arm=f"{key}={value}", seed=s, params={key: value}) for key, values in sweeps.items() for value in values for s in range(10)]
    out += [dict(base, arm=f"flip={f}", seed=s, flip=f) for f in (0.02, 0.05, 0.1) for s in range(10)]
    out += [dict(base, arm="shuffled", seed=s, shuffle=True) for s in range(10)]
    return out


@experiment("pilot", run_other)
def others():
    """Single tree, random forest, AdaBoost, LightGBM and XGBoost at the main setting."""
    return [dict(arm=m, d=31, k=4, n=3000, seed=s, model=m) for m in ("tree", "forest", "adaboost", "lightgbm", "xgboost") for s in range(10)]


@experiment("pilot", run_lib)
def libs():
    """Learning curves for LightGBM and XGBoost at the main setting."""
    return [dict(arm=m, d=31, k=4, n=3000, seed=s, model=m) for m in ("lightgbm", "xgboost") for s in range(10)]


@experiment("pilot", run_other)
def limit():
    """Other tree methods on k=3 with many inputs."""
    return [dict(arm=m, d=d, k=3, n=10000, seed=s, model=m) for d in (63, 127) for m in ("tree", "forest", "adaboost") for s in range(3)]


@experiment("pilot", run_mlp)
def mlp():
    """Networks trained with SGD or AdamW for k=3..5."""
    return [dict(arm=f"mlp-{o}", d=31, k=k, n=n, seed=s, optim=o, steps=20000) for o in ("sgd", "adamw") for k in (3, 4, 5) for n in (3000, 10000) for s in range(3)]


@experiment("pilot", run_mlp)
def mlp6():
    """Networks with SGD on k=6."""
    return [dict(arm="mlp-sgd", d=31, k=6, n=n, seed=s, optim="sgd", steps=40000) for n in (3000, 10000) for s in range(3)]


@experiment("pilot", run_reweight)
def reweight_core():
    """Reweighted forest at the main setting and nearby, with shuffled, noisy and size variants."""
    out = [dict(arm="reweight", d=31, k=k, n=n, seed=s) for k, n in ((3, 3000), (4, 1000), (4, 3000), (4, 10000)) for s in range(10)]
    out += [dict(arm="reweight-shuffled", d=31, k=4, n=3000, seed=s, shuffle=True) for s in range(10)]
    out += [dict(arm=f"reweight-flip={f}", d=31, k=4, n=3000, seed=s, flip=f) for f in (0.02, 0.05, 0.1) for s in range(10)]
    out += [dict(arm=f"reweight-trees={m}", d=31, k=4, n=3000, seed=s, trees=m) for m in (100, 500) for s in range(10)]
    out += [dict(arm="reweight-mtry=10", d=31, k=4, n=3000, seed=s, mtry=10) for s in range(10)]
    return out


@experiment("pilot", run_reweight)
def reweight_hard():
    """Reweighted forest on harder settings."""
    out = [dict(arm="reweight", d=31, k=5, n=10000, seed=s) for s in range(10)]
    out += [dict(arm="reweight", d=31, k=6, n=10000, seed=s) for s in range(5)]
    out += [dict(arm="reweight", d=63, k=4, n=10000, seed=s) for s in range(5)]
    out += [dict(arm="reweight", d=127, k=3, n=10000, seed=s) for s in range(5)]
    return out


@experiment("pilot", run_boost)
def boost_long():
    """Boosting with 4000 rounds on the harder settings, for comparison with the reweighted forest."""
    out = [dict(arm="boost-4000", d=31, k=5, n=10000, seed=s, rounds=4000) for s in range(10)]
    out += [dict(arm="boost-4000", d=31, k=6, n=10000, seed=s, rounds=4000) for s in range(5)]
    out += [dict(arm="boost-4000", d=63, k=4, n=10000, seed=s, rounds=4000) for s in range(5)]
    return out


@experiment("pilot", run_boost)
def boost_flip():
    """Boosting with 4000 rounds on 2% and 10% flipped labels."""
    return [dict(arm=f"boost-4000-flip={f}", d=31, k=4, n=3000, seed=s, rounds=4000, flip=f) for f in (0.02, 0.1) for s in range(10)]


@experiment("pilot", run_mlp)
def mlp_flip():
    """Networks with SGD on 2% and 10% flipped labels."""
    return [dict(arm=f"mlp-sgd-flip={f}", d=31, k=4, n=3000, seed=s, optim="sgd", steps=20000, flip=f) for f in (0.02, 0.1) for s in range(5)]


def _load(name):
    path = RUNS / f"{name}.jsonl"
    return [json.loads(line) for line in open(path)] if path.exists() else []


# ---------------------------------------------------------------- E1: hidden build-up or one lucky tree?

@experiment("e1", run_progress)
def progress():
    """E1a/E1c. 200 runs at the main setting with progress measures and tree removal, plus 50 shuffled-label runs."""
    base = dict(d=31, k=4, n=3000, rounds=3000)
    out = [dict(base, arm="progress", seed=s) for s in range(200)]
    out += [dict(base, arm="progress-shuffled", seed=s, shuffle=True) for s in range(50)]
    return out


@experiment("e1", run_restart)
def restart():
    """E1b. Stop each solved progress run at 25/50/75/90% of its jump, then keep boosting on fresh data (needs progress)."""
    jumps = {r["seed"]: r["jump"] for r in _load("progress") if r["arm"] == "progress" and r["jump"]}
    base = dict(d=31, k=4, n=3000, rounds=3000)
    out = [dict(base, arm="fresh", seed=s, stop=0, frac=0.0) for s in sorted(jumps)]
    for frac in (0.25, 0.5, 0.75, 0.9):
        for s in sorted(jumps):
            stop = max(1, round(frac * jumps[s]))
            out += [dict(base, arm=arm, seed=s, stop=stop, frac=frac) for arm in ("warm", "shuffled_warm")]
    return out
