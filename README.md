# Grokking in Gradient-Boosted Trees

Code for a course project (CS480/680, University of Waterloo, Fall 2026) by Vansh Wahi.

*Grokking* is a training behaviour first seen in neural networks: a model fits its training data early, stays near chance on new data for a long stretch of training, and then suddenly learns the underlying rule. This project studies the same behaviour in gradient-boosted decision trees.

The task is a **hidden XOR** (sparse parity). Each example has `d` random bits, and the label is 1 when an odd number of `k` hidden bits are 1. No single input, and no smaller group of the hidden bits, carries any signal about the label. Greedy tree splits rely on exactly that kind of signal.

## Setup

Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost and LightGBM also need the OpenMP runtime: `brew install libomp`.

## Running

```bash
python run.py --list              # experiments and groups
python run.py timing --jobs 8     # one experiment
python run.py e1 --jobs 8         # every experiment in a group
python analysis.py                # apply each experiment's decision rules and print the reported numbers
python figures/report.py          # the report's figures, into runs/figures/
```

Each run appends one JSON line to `runs/<experiment>.jsonl`. The line holds the run's settings and results: final test accuracy, the jump round, and per-round curves where recorded. Runs already in the file are skipped, so you can restart an interrupted command. Each run uses one CPU thread, and `--jobs` sets how many run at once. All experiments run on a CPU; no GPU is needed. Experiments marked "needs ..." read earlier results, so run them after those. The real-data experiments download a few OpenML datasets into `data/` on first use; if that fails with a certificate error on macOS, run `pip install certifi` and set `SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")`.

## Definitions

- **Main setting**: `k = 4` hidden bits among `d = 31` inputs, `n = 3000` training and 4000 test examples. The model is scikit-learn's `HistGradientBoostingClassifier` at default settings, without early stopping.
- **Jump round**: the first boosting round where test accuracy is above 90%. A run that reaches it is *solved*.
- **Grokking**: training accuracy reaches 99% at least 50 rounds before the jump.

Each experiment's decision rules are written in [`grok/experiments.py`](grok/experiments.py) and committed before its full run.

## Experiments

| Group | Question | Experiments |
|---|---|---|
| `pilot` | Does boosting grok at all? | `timing`, `grid`, `scale`, `knobs`, `others`, `libs`, `limit`, `mlp`, `mlp6`, `mlp_flip`, `reweight_core`, `reweight_hard`, `boost_long`, `boost_flip` |
| `e1` | Hidden build-up or one lucky tree? | `progress`: 200 runs with progress measures and per-tree shares of the signal; `restart`: continue boosting on fresh data from 25-90% of the jump |
| `e2` | How does the delay grow? | `e2_size` (hidden inputs by all inputs), `e2_data` (training size), `e2_shape` (depth, leaves, learning rate, leaf size) |
| `e3` | How do other models compare, and what does the delay cost? | `e3_stop` (early stopping), `e3_tune` and `e3_noise` (tuned boosting on noisy labels), `e3_big` and `e3_big_net` (255-511 inputs), `e3_net` and `mlp_more` (networks) |
| `e4` | Can the answers give a better method? | `e4_tune` and `e4`: reweighted boosting, which samples split inputs by credit earned on held-out examples |
| `e5` | Does it happen on real data? | `e5`: six OpenML datasets; `e5b`: a hidden XOR over median-cut real inputs |

`python run.py --list` shows the number of runs in each.

## Main findings

- Boosted trees fit the training data by about round 160 and learn the hidden XOR a median of 270 rounds later, at default settings.
- The model's score lines up with the hidden rule long before accuracy moves, but the jump is a cascade of many trees in the last ~50 rounds, not one lucky tree.
- The delay grows as the 0.6-0.7 power of the number of possible hidden sets, falls with more data, needs trees at least as deep as the rule, and scales with 1/learning rate.
- Early stopping at library defaults ends almost every run before the jump (test accuracy 53% instead of 98%). Correlated real inputs remove the delay.
- Reweighted boosting solves more runs than XGBoost and copes better with noisy labels, but missed its pre-set targets with 6 hidden inputs and 10% flipped labels.

## Layout

```
grok/data.py          hidden-XOR data and OpenML loaders
grok/models.py        one function per model family
grok/measures.py      statistics read from trained trees
grok/experiments.py   every experiment's settings and decision rules
run.py                runs experiments in parallel
analysis.py           applies the decision rules and prints the reported numbers
figures/              figure scripts (pilot.py for the proposal, report.py for the report)
runs/                 results (not tracked)
```

## Reproducibility

Every run is fixed by its settings and seed. The hidden bits, the data and any label noise all come from `(d, k, n, seed)`. `runs/versions.json` records the library versions used, which are pinned in `requirements.txt`. The scikit-learn boosting runs give identical results on a 2-CPU Colab machine and on an Apple M5 Pro. Some runs of the other models change slightly between library versions, but their averages stay the same.
