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
python run.py pilot --jobs 8      # every experiment in a group
python figures/pilot.py           # summary table and the pilot figure
```

Each run appends one JSON line to `runs/<experiment>.jsonl`. The line holds the run's settings and results: final test accuracy, the jump round, and per-round curves where recorded. Runs already in the file are skipped, so you can restart an interrupted command. Each run uses one CPU thread, and `--jobs` sets how many run at once. All experiments run on a CPU; no GPU is needed.

## Definitions

- **Main setting**: `k = 4` hidden bits among `d = 31` inputs, `n = 3000` training and 4000 test examples. The model is scikit-learn's `HistGradientBoostingClassifier` at default settings, without early stopping.
- **Jump round**: the first boosting round where test accuracy is above 90%. A run that reaches it is *solved*.
- **Grokking**: training accuracy reaches 99% at least 50 rounds before the jump.

Each experiment's decision rules are written in [`grok/experiments.py`](grok/experiments.py) and committed before its full run.

## Experiments

| Name | What it runs |
|---|---|
| `timing` | 60 runs at the main setting: how often and when the jump happens |
| `grid` | hidden bits `k = 2..6` by training size `n` |
| `scale` | number of inputs `d` by hidden bits `k` |
| `knobs` | tree size, learning rate, leaf size, label noise and shuffled labels, one at a time |
| `others`, `libs`, `limit` | single tree, random forest, AdaBoost, LightGBM and XGBoost |
| `mlp`, `mlp6`, `mlp_flip` | a one-hidden-layer network for comparison |
| `reweight_core`, `reweight_hard` | reweighted forest: forests that sample split inputs by the previous forest's importance |
| `boost_long`, `boost_flip` | boosting with 4000 rounds on harder and noisy settings |

`python run.py --list` shows the number of runs in each.

## Layout

```
grok/data.py          hidden-XOR data
grok/models.py        one function per model family
grok/measures.py      statistics read from trained trees
grok/experiments.py   every experiment's settings and decision rules
run.py                runs experiments in parallel
figures/              figure scripts
runs/                 results (not tracked)
```

## Reproducibility

Every run is fixed by its settings and seed. The hidden bits, the data and any label noise all come from `(d, k, n, seed)`. `runs/versions.json` records the library versions used, which are pinned in `requirements.txt`. The scikit-learn boosting runs give identical results on a 2-CPU Colab machine and on an Apple M5 Pro. Some runs of the other models change slightly between library versions, but their averages stay the same.
