"""Figures for the final report, drawn from the results in runs/.

    python figures/report.py                 every figure into runs/figures/
    python figures/report.py --only e1       one figure
"""
import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#7d5bc9"
EVERY = 5
RNG = np.random.default_rng(0)


def load(name, root="runs"):
    path = Path(root) / f"{name}.jsonl"
    return [json.loads(line) for line in open(path)] if path.exists() else []


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 7,
        "axes.titlelocation": "left", "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 6, "lines.linewidth": 1.1,
    })


def finish(fig, axes, out):
    for axis in np.ravel(axes):
        axis.grid(axis="y", color=GRID, lw=0.5)
        axis.set_axisbelow(True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("wrote", out)


def median_ci(values, reps=2000):
    values = np.asarray(values)
    draws = [np.median(RNG.choice(values, len(values))) for _ in range(reps)]
    return np.median(values), np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def fig_e1(out):
    """Hidden progress, where the jump's signal comes from, and the restart test."""
    rows = load("progress")
    main = [r for r in rows if r["arm"] == "progress"]
    shuffled = [r for r in rows if r["arm"] == "progress-shuffled"]
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(5.5, 1.45), constrained_layout=True)

    picks = sorted((r for r in main if r["jump"]), key=lambda r: r["jump"])
    picks = [picks[int(q * (len(picks) - 1))] for q in (0.15, 0.5, 0.85)]
    for i, r in enumerate(picks):
        rounds = EVERY * np.arange(1, len(r["test"]) + 1)
        a.plot(rounds, 100 * np.array(r["train"]), color=ORANGE, lw=0.9, ls="--", label="train" if i == 0 else None)
        a.plot(rounds, 100 * np.array(r["test"]), color=BLUE, label="test" if i == 0 else None)
    a.set(xscale="log", xlim=(5, 3000), ylim=(40, 102), xlabel="round", ylabel="accuracy (%)", title="(a) Three runs")
    a.set_xticks([10, 100, 1000], ["10", "100", "1k"])
    a.minorticks_off()
    a.legend(loc="upper left", handlelength=1.4, labelspacing=0.1, borderaxespad=0.1)

    window = np.arange(-80, 25)
    late = [r for r in main if r["jump"] and r["jump"] >= 450]
    for key, color, label in (("align", BLUE, "alignment"), ("dependence", AQUA, "dependence")):
        series = np.array([[r[key][(r["jump"] - 1) // EVERY + i] for i in window] for r in late])
        q = np.percentile(series, [25, 50, 75], axis=0)
        b.fill_between(EVERY * window, q[0], q[2], color=color, alpha=0.18, lw=0)
        b.plot(EVERY * window, q[1], color=color, label=label)
    null = np.percentile([s["align"][i] for s in shuffled for i in range(20, 600)], 99)
    b.axhline(null, color=MUTED, lw=0.7, ls=":")
    b.set(xlabel="rounds from jump", ylim=(0, 1), xticks=[-400, -200, 0], title="(b) Hidden progress")
    b.legend(loc="upper left", handlelength=1.4, labelspacing=0.1)

    shares = [r for r in main if r["jump"] and r.get("len_plateau", 0) > 0 and r.get("top1_share") is not None]
    groups = [("top\ntree", "top1_share"), ("plateau\ntrees", "plateau_share"), ("last 50\nrounds", "before_jump_share")]
    data = [np.clip([r[key] for r in shares if r[key] is not None], -0.1, 1.1) for _, key in groups]
    parts = c.violinplot(data, showextrema=False, widths=0.75)
    for body, color in zip(parts["bodies"], (ORANGE, AQUA, BLUE)):
        body.set_facecolor(color)
        body.set_alpha(0.55)
        body.set_edgecolor("none")
    c.scatter(range(1, 4), [np.median(v) for v in data], color=INK, s=6, zorder=3)
    c.set_xticks(range(1, 4), [g for g, _ in groups], fontsize=5.5)
    c.set(ylabel="share of parity signal", ylim=(-0.1, 1.1), title="(c) Signal at the jump")

    restart = load("restart")
    cap = 3000
    fresh = {r["seed"]: r["jump"] or cap for r in restart if r["arm"] == "fresh"}
    fracs = (0.25, 0.5, 0.75, 0.9)
    for arm, color, marker, shift, label in (("warm", BLUE, "o", -0.012, "warm"), ("shuffled_warm", ORANGE, "s", 0.012, "shuffled-warm")):
        stats = [median_ci([np.log((r["jump"] or cap) / fresh[r["seed"]]) for r in restart if r["arm"] == arm and r["frac"] == f]) for f in fracs]
        mid, lo, hi = (np.exp([s[i] for s in stats]) for i in range(3))
        d.errorbar(np.arange(4) + 10 * shift, mid, yerr=[mid - lo, hi - mid], color=color, marker=marker, ms=2.5, lw=1, capsize=1.5, label=label)
    d.axhline(1, color=MUTED, lw=0.7, ls=":")
    d.set(xlabel="stop (% of jump)", ylabel="rounds vs fresh", ylim=(0.35, 1.5), title="(d) Restart test")
    d.set_xticks(range(4), ["25", "50", "75", "90"])
    d.legend(loc="lower left", handlelength=1.4, labelspacing=0.1)
    finish(fig, (a, b, c, d), out)


def fig_overview(out):
    """One typical run: fit, plateau, jump, and the hidden progress underneath the plateau."""
    rows = load("progress")
    main = [r for r in rows if r["arm"] == "progress"]
    shuffled = [r for r in rows if r["arm"] == "progress-shuffled"]
    solved = [r for r in main if r["jump"]]
    groks = [r for r in solved if r["fit_round"] and r["jump"] - r["fit_round"] >= 50]
    jump, fit = np.median([r["jump"] for r in solved]), np.median([r["fit_round"] for r in groks])
    run = min(groks, key=lambda r: abs(r["jump"] - jump) + abs(r["fit_round"] - fit))
    stops = [r["stopped"] for r in load("e3_stop") if r["arm"] == "sklearn-patience=10" and r["stopped"]]
    null = np.percentile([s["align"][i] for s in shuffled for i in range(20, 600)], 99)

    rounds = EVERY * np.arange(1, len(run["test"]) + 1)
    end = run["jump"] + 250
    keep = rounds <= end
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.25), constrained_layout=True)
    for axis in (a, b):
        axis.axvspan(run["fit_round"], run["jump"], color=GRID, alpha=0.6, lw=0)
        axis.set(xlim=(0, end), xlabel="round")
    a.plot(rounds[keep], 100 * np.array(run["train"])[keep], color=ORANGE, lw=0.9, ls="--", label="train")
    a.plot(rounds[keep], 100 * np.array(run["test"])[keep], color=BLUE, label="test")
    if stops:
        a.axvline(np.median(stops), color=MUTED, lw=0.7, ls=":")
        a.text(np.median(stops) + 8, 62, "early stopping", color=MUTED, fontsize=5.5, va="bottom")
    a.text((run["fit_round"] + run["jump"]) / 2, 75, "plateau", color=MUTED, fontsize=6, ha="center")
    a.set(ylim=(40, 102), ylabel="accuracy (%)", title="(a) Accuracy")
    a.legend(loc="lower right", handlelength=1.4, labelspacing=0.1)

    align = np.array(run["align"])
    show = keep & (align > 0)
    b.plot(rounds[show], align[show], color=AQUA)
    b.axhline(null, color=MUTED, lw=0.7, ls=":")
    b.text(end - 10, null * 1.15, "shuffled labels, 99th pct.", color=MUTED, fontsize=5.5, ha="right", va="bottom")
    b.set(yscale="log", ylim=(0.005, 1), ylabel="alignment", title="(b) Alignment with the hidden XOR")
    b.set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    b.minorticks_off()
    finish(fig, (a, b), out)
    print(f"overview run: seed {run['seed']}, fit {run['fit_round']}, jump {run['jump']}, early stop median {np.median(stops)}")


def jump_stats(rows, cap):
    """Median jump with IQR, counting unsolved runs as later than the cap; median None when censored."""
    values = np.array([r["jump"] if r["jump"] else 10 * cap for r in rows], dtype=float)
    q = np.percentile(values, [25, 50, 75])
    return (None if q[1] > cap else q[1]), min(q[0], cap), min(q[2], cap)


def fig_e2(out):
    """How the delay grows with problem size, data, tree depth and learning rate."""
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(5.5, 1.45), constrained_layout=True)
    size = defaultdict(list)
    for r in load("e2_size"):
        size[(r["k"], r["d"])].append(r)
    for k, color, marker in ((2, MUTED, "s"), (3, BLUE, "o"), (4, ORANGE, "^"), (5, PURPLE, "D")):
        pts = [(comb(dd, k),) + jump_stats(g, 10000) for (kk, dd), g in sorted(size.items()) if kk == k]
        solved = [(x, m) for x, m, lo, hi in pts if m]
        if solved:
            a.plot(*zip(*solved), color=color, marker=marker, ms=2.5, lw=1, label=f"k={k}")
        for x, m, lo, hi in pts:
            if not m:
                a.scatter([x], [10000], facecolors="none", edgecolors=color, marker=marker, s=8, lw=0.8)
    a.set(xscale="log", yscale="log", xlabel="possible hidden sets", ylabel="median jump round", title="(a) Problem size")
    a.legend(loc="upper left", handlelength=1.4, labelspacing=0.1, borderaxespad=0.1)

    data = defaultdict(list)
    for r in load("e2_data"):
        data[r["n"]].append(r)
    pts = [(n,) + jump_stats(g, 10000) for n, g in sorted(data.items())]
    xs = [p[0] for p in pts if p[1]]
    b.errorbar(xs, [p[1] for p in pts if p[1]], yerr=[[p[1] - p[2] for p in pts if p[1]], [p[3] - p[1] for p in pts if p[1]]],
               color=BLUE, marker="o", ms=2.5, lw=1, capsize=1.5)
    for n, m, lo, hi in pts:
        if not m:
            b.scatter([n], [10000], facecolors="none", edgecolors=BLUE, s=8, lw=0.8)
    b.set(xscale="log", yscale="log", xlabel="training examples $n$", title="(b) Data")

    shape = defaultdict(list)
    for r in load("e2_shape"):
        shape[r["arm"]].append(r)
    depths = [(3, "max_depth=3"), (4, "max_depth=4"), (5, "max_depth=5"), (6, "max_depth=6"), (8, "max_depth=8"), (12, "default")]
    solved = [sum(r["jump"] is not None for r in shape[arm]) / max(len(shape[arm]), 1) for _, arm in depths]
    c.bar(range(len(depths)), [100 * v for v in solved], color=AQUA, width=0.65)
    c.set_xticks(range(len(depths)), [str(x) if x < 12 else "$\\infty$" for x, _ in depths])
    c.set(xlabel="maximum depth", ylabel="runs solved (%)", ylim=(0, 105), title="(c) Tree depth")

    lrs = [(0.03, "learning_rate=0.03"), (0.1, "default"), (0.3, "learning_rate=0.3")]
    pts = [(lr,) + jump_stats(shape[arm], 10000) for lr, arm in lrs if shape[arm]]
    pts = [p for p in pts if p[1]]
    if pts:
        d.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]],
                   color=ORANGE, marker="o", ms=2.5, lw=1, capsize=1.5, label="median")
        ref = pts[len(pts) // 2]
        xs = np.array([0.025, 0.35])
        d.plot(xs, ref[1] * ref[0] / xs, color=MUTED, lw=0.7, ls=":", label="1/learning rate")
    d.set(xscale="log", yscale="log", xlabel="learning rate", title="(d) Learning rate")
    d.set_xticks([0.03, 0.1, 0.3], ["0.03", "0.1", "0.3"])
    d.minorticks_off()
    d.legend(loc="upper right", handlelength=1.4, labelspacing=0.1)
    finish(fig, (a, b, c, d), out)


def fig_e34(out):
    """Early stopping, noisy labels, and reweighted boosting."""
    fig, (a, b, d) = plt.subplots(1, 3, figsize=(5.5, 1.6), constrained_layout=True)
    box = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    stop = defaultdict(list)
    for r in load("e3_stop"):
        stop[r["arm"]].append(r)
    for arm, color, marker, label in (("sklearn-patience=10", BLUE, "o", "scikit-learn"), ("lightgbm-patience=50", AQUA, "^", "LightGBM"),
                                      ("xgboost-patience=50", ORANGE, "s", "XGBoost")):
        rows = [r for r in stop[arm] if r["full_jump"]]
        a.scatter([r["full_jump"] for r in rows], [r["stopped"] for r in rows], color=color, marker=marker, s=5, lw=0, alpha=0.85, label=label)
    a.plot([1, 5000], [1, 5000], color=MUTED, lw=0.7, ls=":")
    a.set(xscale="log", yscale="log", xlim=(20, 3500), ylim=(0.7, 5000), xlabel="jump round (no stopping)", ylabel="early-stop round", title="(a) Early stopping")
    a.legend(loc="upper left", handlelength=1, labelspacing=0.1, borderaxespad=0.1, markerscale=1.5, **box)

    noise = defaultdict(list)
    for r in load("e3_noise"):
        noise[(r["arm"], r["flip"])].append(r["final"])
    for arm, color, marker, label in (("network", ORANGE, "v", "network"), ("reweighted-forest", AQUA, "^", "reweighted forest"),
                                      ("boost-tuned", PURPLE, "D", "tuned boosting"), ("boost-default", BLUE, "o", "boosting"),
                                      ("forest", MUTED, "s", "random forest")):
        flips = sorted(f for (g, f) in noise if g == arm)
        if flips:
            means = [100 * np.mean(noise[(arm, f)]) for f in flips]
            sds = [100 * np.std(noise[(arm, f)]) for f in flips]
            b.errorbar([100 * f for f in flips], means, yerr=sds, color=color, marker=marker, ms=2.5, lw=1, capsize=1.5, label=label)
    b.set(xlabel="flipped labels (%)", ylabel="test accuracy (%)", ylim=(22, 103), xticks=[0, 2, 5, 10], title="(b) Noisy labels")
    b.legend(loc="lower left", ncol=2, handlelength=1.2, labelspacing=0.05, columnspacing=0.6, borderaxespad=0.1, fontsize=5)

    e4 = defaultdict(list)
    for r in load("e4"):
        e4[(r["setting"], r["arm"])].append(r)
    for arm, color, label in (("reweight-heldout", AQUA, "held-out"), ("reweight-train", ORANGE, "training gain")):
        for setting, style, name in (("main", "-", "4 hidden"), ("k6", "--", "6 hidden")):
            rows = e4[(setting, arm)]
            if rows:
                series = np.array([r["share"] for r in rows])
                rounds = np.arange(1, series.shape[1] + 1) * rows[0].get("block", 50)
                d.plot(rounds, 100 * np.median(series, 0), color=color, ls=style, label=f"{label}, {name}")
    d.axhline(100 * 4 / 31, color=MUTED, lw=0.7, ls=":")
    d.set(xlabel="round", ylabel="hidden-input weight (%)", ylim=(0, 100), title="(c) Learned input weights")
    d.legend(loc="center right", handlelength=1.6, labelspacing=0.05, borderaxespad=0.1, fontsize=5, **box)
    finish(fig, (a, b, d), out)


FIGURES = dict(overview=fig_overview, e1=fig_e1, e2=fig_e2, e34=fig_e34)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(FIGURES))
    ap.add_argument("--out", default="runs/figures")
    ap.add_argument("--format", default="pdf")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    style()
    for name in args.only:
        FIGURES[name](f"{args.out}/{name}.{args.format}")
