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

E2 rules, fixed on 2026-12-14 before the full run. Jump rounds come from runs capped at 10000 rounds; a setting
whose median run does not solve within the cap is reported as censored and left out of fits.
  size       For k = 3 and k = 4 separately, fit log(median jump) = a log C(d, k) + b over d. Square-root search if
             the bootstrap 95% interval of a contains 0.5; blind search if it contains 1.
  shape      Trees shallower than k cannot ask about all hidden bits: at max_depth 3, at most 1 of 20 runs solves.
             Rounds scale with 1 / learning rate if the 95% interval of the slope of log(median jump) on
             log(learning rate) contains -1.

E3 rules, fixed on 2026-12-14 before the full run.
  stopping   Early stopping hides the rule if, at default patience (10 for scikit-learn, 50 for XGBoost and
             LightGBM), at least half the runs that solve when trained for all rounds stop before their jump.
  noise      Each noise level gets the scikit-learn configuration with the best mean validation accuracy over
             tuning seeds 100-109 (validation labels are noisy too). The reweighted forest keeps its noise
             advantage if at 10% flips it beats tuned boosting by at least 5 points of mean test accuracy
             (one-sided Welch t-test, p < 0.01).
  networks   A network setting shows the delay if at least 3 of 5 runs reach 99% training accuracy at least
             2000 steps before test accuracy passes 90%.

E4 rules, fixed on 2026-12-15 before the full run. Reweighted boosting ("heldout" score) is tuned on seeds 100-109
over depth, input-subset size, blend and block size; the configuration solving the most tuning runs within 2000
rounds, summed over the four tuning settings, is used for every reweighting arm (ties: first in grid order).
Plain XGBoost and the random-subset control use the same depth, learning rate and rounds.
  pass       (a) at k=6, d=31, n=10000 at least 15 of 30 runs solve within 2000 rounds, or (b) at the main setting
             with 10% flips at least 16 of 20 solve; and (c) at the main setting it solves no more than 2 fewer
             runs than plain XGBoost, with a median jump no more than 1.5 times plain XGBoost's.

E5 rules, fixed on 2026-12-15 before the full run. Ten stratified 70/30 splits per dataset.
  delay      A dataset shows delayed learning if in at least 5 of 10 splits scikit-learn boosting's test accuracy
             rises by at least 10 points after training accuracy first reaches 99% (its late gain).
  stopping   Early stopping (patience 10, 10% validation) costs accuracy on a dataset if its mean test accuracy is
             at least 2 points below training all 3000 rounds (paired t-test, p < 0.01).
  harm       Reweighted boosting does no harm on a standard dataset (electricity, MagicTelescope) if its mean test
             accuracy is within 1 point of plain XGBoost's.

E5b rules, fixed on 2026-12-15 before the full run. A hidden XOR of k median-cut inputs from higgs (28 inputs) or
MagicTelescope (10 inputs), n=3000, 3000 rounds, 20 runs each, against uniform random bits with the same number of
inputs. Correlated inputs keep the delay if at k=4 the runs meeting the grokking rule on real inputs number at
least half of those on matched uniform bits.
"""
import json
import os
from pathlib import Path

from .data import DATASETS

from .models import (
    run_boost, run_early, run_lib, run_mixed, run_mlp, run_other, run_progress, run_restart, run_real, run_real_xor, run_reweight, run_rwboost, run_tune, run_until,
)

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


# ---------------------------------------------------------------- E2: how the delay grows

@experiment("e2", run_until)
def e2_size():
    """E2a. Hidden bits k by inputs d with 10000 examples, 20 runs each (k=5 only up to d=31), capped at 10000 rounds."""
    settings = [(k, d) for k in (2, 3, 4) for d in (15, 31, 63, 127)] + [(5, 15), (5, 31)]
    return [dict(arm="size", d=d, k=k, n=10000, seed=s, cap=10000) for k, d in settings for s in range(20)]


@experiment("e2", run_until)
def e2_data():
    """E2b. Training-set size n at k=4, d=31, 20 runs each."""
    return [dict(arm="data", d=31, k=4, n=n, seed=s, cap=10000) for n in (1000, 2000, 3000, 5000, 10000, 20000) for s in range(20)]


@experiment("e2", run_until)
def e2_shape():
    """E2c. Tree depth, leaves, learning rate and leaf size at the main setting, one at a time, 20 runs each."""
    sweeps = dict(max_depth=(3, 4, 5, 6, 8), max_leaf_nodes=(8, 16, 63, 127), learning_rate=(0.03, 0.3), min_samples_leaf=(5, 100))
    base = dict(d=31, k=4, n=3000, cap=10000)
    out = [dict(base, arm="default", seed=s) for s in range(20)]
    out += [dict(base, arm=f"{key}={value}", seed=s, params={key: value}) for key, values in sweeps.items() for value in values for s in range(20)]
    return out


# ---------------------------------------------------------------- E3: comparisons and the cost in practice

TUNE_GRID = [
    dict(learning_rate=lr, min_samples_leaf=leaf, l2_regularization=l2, max_leaf_nodes=leaves, max_features=features)
    for lr in (0.03, 0.1) for leaf in (20, 100) for l2 in (0.0, 10.0) for leaves in (15, 31) for features in (1.0, 0.5)
]
FLIPS = (0.0, 0.02, 0.05, 0.1)


def _tuned(flip):
    """The grid configuration with the best mean validation accuracy at this noise level, or None before tuning."""
    scores = {}
    for r in _load("e3_tune"):
        if r["flip"] == flip:
            scores.setdefault(json.dumps(r["params"], sort_keys=True), []).append(r["val"])
    if not scores:
        return None
    order = [json.dumps(p, sort_keys=True) for p in TUNE_GRID]
    best = max(order, key=lambda key: (sum(scores.get(key, [0])) / len(scores.get(key, [0])), -order.index(key)))
    return json.loads(best)


@experiment("e3", run_early)
def e3_stop():
    """E3a. Early stopping on a 10% validation split against training for all 3000 rounds, 50 runs each."""
    arms = [("sklearn", 10), ("sklearn", 50), ("sklearn", 200), ("xgboost", 50), ("lightgbm", 50)]
    return [dict(arm=f"{lib}-patience={p}", d=31, k=4, n=3000, seed=s, rounds=3000, lib=lib, patience=p) for lib, p in arms for s in range(50)]


@experiment("e3", run_tune)
def e3_tune():
    """E3b tuning. 32 scikit-learn configurations at each noise level on tuning seeds 100-109."""
    return [dict(arm="tune", d=31, k=4, n=3000, seed=s, rounds=3000, flip=f, params=p) for f in FLIPS for p in TUNE_GRID for s in range(100, 110)]


@experiment("e3", run_mixed)
def e3_noise():
    """E3b. Tuned and default boosting, reweighted forest, random forest and network at 0-10% label flips, 20 runs each (needs e3_tune)."""
    base = dict(d=31, k=4, n=3000)
    out = []
    for f in FLIPS:
        tuned = _tuned(f)
        for s in range(20):
            out.append(dict(base, arm="boost-default", seed=s, flip=f, family="boost", rounds=3000))
            if tuned:
                out.append(dict(base, arm="boost-tuned", seed=s, flip=f, family="boost", rounds=3000, params=tuned))
            out.append(dict(base, arm="reweighted-forest", seed=s, flip=f, family="reweight"))
            out.append(dict(base, arm="forest", seed=s, flip=f, family="other", model="forest"))
            out.append(dict(base, arm="network", seed=s, flip=f, family="mlp", optim="sgd", steps=20000))
    return out


@experiment("e3", run_mixed)
def e3_big():
    """E3c. k=3 with 255 or 511 inputs and 10000 or 30000 examples, every model family, 5 runs each."""
    out = []
    for d in (255, 511):
        for n in (10000, 30000):
            base = dict(d=d, k=3, n=n)
            for s in range(5):
                out.append(dict(base, arm="boosting", seed=s, family="until", cap=10000))
                out += [dict(base, arm=m, seed=s, family="other", model=m) for m in ("tree", "forest", "adaboost")]
                out.append(dict(base, arm="reweighted-forest", seed=s, family="reweight"))
                out.append(dict(base, arm="network", seed=s, family="mlp", optim="sgd", steps=20000))
    return out


@experiment("e3", run_mlp)
def e3_big_net():
    """E3c follow-up. Networks on the large problems with 300000 steps, 15 times the first budget, 5 runs each."""
    return [
        dict(arm="network-300k", d=d, k=3, n=n, seed=s, optim="sgd", steps=300000, eval_every=2000)
        for d in (255, 511) for n in (10000, 30000) for s in range(5)
    ]


@experiment("e3", run_mlp)
def e3_net():
    """E3d. Networks at k=4 with 1000 or 3000 examples, three weight decays and two optimizers, 5 runs each."""
    return [
        dict(arm=f"net-{o}-wd={wd}", d=31, k=4, n=n, seed=s, optim=o, wd=wd, steps=40000)
        for n in (1000, 3000) for wd in (0.0, 0.01, 0.1) for o in ("sgd", "adamw") for s in range(5)
    ]


@experiment("e3", run_mlp)
def mlp_more():
    """Extra seeds for the pilot network runs, bringing each to 10 runs."""
    out = [dict(arm=f"mlp-{o}", d=31, k=k, n=n, seed=s, optim=o, steps=20000) for o in ("sgd", "adamw") for k in (3, 4, 5) for n in (3000, 10000) for s in range(3, 10)]
    out += [dict(arm="mlp-sgd", d=31, k=6, n=n, seed=s, optim="sgd", steps=40000) for n in (3000, 10000) for s in range(3, 10)]
    out += [dict(arm=f"mlp-sgd-flip={f}", d=31, k=4, n=3000, seed=s, optim="sgd", steps=20000, flip=f) for f in (0.02, 0.1) for s in range(5, 10)]
    return out


# ---------------------------------------------------------------- E4: reweighted boosting

RW_GRID = [
    dict(depth=depth, colsample=colsample, blend=blend, block=block)
    for depth in (6, 8) for colsample in (0.3, 0.6) for blend in (0.3, 0.7) for block in (25, 50)
]
E4_SETTINGS = dict(main=dict(d=31, k=4, n=3000), k5=dict(d=31, k=5, n=10000), k6=dict(d=31, k=6, n=10000), flip10=dict(d=31, k=4, n=3000, flip=0.1))


def _rw_config():
    """The tuned reweighted-boosting configuration, or None before e4_tune has run."""
    solved = {}
    for r in _load("e4_tune"):
        key = json.dumps({k: r[k] for k in RW_GRID[0]}, sort_keys=True)
        solved[key] = solved.get(key, 0) + (r["jump"] is not None)
    if not solved:
        return None
    order = [json.dumps(c, sort_keys=True) for c in RW_GRID]
    return json.loads(max(order, key=lambda key: (solved.get(key, -1), -order.index(key))))


@experiment("e4", run_rwboost)
def e4_tune():
    """E4 tuning. 16 reweighted-boosting configurations on four settings, tuning seeds 100-109, 2000 rounds."""
    return [
        dict(setting, arm=f"tune-{name}", seed=s, rounds=2000, score="heldout", **config)
        for name, setting in E4_SETTINGS.items() for config in RW_GRID for s in range(100, 110)
    ]


@experiment("e4", run_mixed)
def e4():
    """E4. Reweighted boosting against plain XGBoost, random input subsets, training-gain scores, the reweighted forest and scikit-learn (needs e4_tune)."""
    config = _rw_config()
    if config is None:
        return []
    settings = dict(E4_SETTINGS, d63=dict(d=63, k=4, n=10000), flip2=dict(d=31, k=4, n=3000, flip=0.02))
    xgb = dict(family="rwboost", rounds=2000, depth=config["depth"], block=config["block"])
    arms = dict(
        plain=dict(xgb, colsample=1.0),
        subsets=dict(xgb, colsample=config["colsample"]),
        **{"reweight-train": dict(xgb, colsample=config["colsample"], blend=config["blend"], score="train")},
        **{"reweight-heldout": dict(xgb, colsample=config["colsample"], blend=config["blend"], score="heldout")},
        **{"reweighted-forest": dict(family="reweight")},
        sklearn=dict(family="boost", rounds=2000),
    )
    return [
        dict(setting, arm=arm, setting=name, seed=s, **extra)
        for name, setting in settings.items() for arm, extra in arms.items() for s in range(30 if name == "k6" else 20)
    ]


# ---------------------------------------------------------------- E5: real datasets

@experiment("e5", run_real)
def e5():
    """E5. Four interaction datasets and two standard ones from OpenML, ten splits each, six models (needs e4_tune)."""
    config = _rw_config()
    if config is None:
        return []
    xgb = dict(rounds=2000, depth=config["depth"], block=config["block"], colsample=config["colsample"], blend=config["blend"])
    models = {
        "sklearn": dict(rounds=3000), "sklearn-early": dict(rounds=3000), "forest": {}, "reweighted-forest": {},
        "xgb-plain": dict(xgb, colsample=1.0), "reweight-heldout": dict(xgb, score="heldout"),
    }
    return [
        dict(arm=model, dataset=name, model=model, seed=s, d=0, k=0, n=0, **extra)
        for name in DATASETS for model, extra in models.items() for s in range(10)
    ]



@experiment("e5", run_real_xor)
def e5b():
    """E5b. Hidden XOR on median-cut real inputs (higgs, MagicTelescope) against uniform bits with as many inputs."""
    sources = [("higgs", 28), ("MagicTelescope", 10)]
    return [
        dict(arm=arm, dataset=name if arm == "real" else "uniform", source=name, d=d, k=k, n=3000, seed=s, rounds=3000)
        for name, d in sources for arm in ("real", "uniform") for k in (3, 4) for s in range(20)
    ]
