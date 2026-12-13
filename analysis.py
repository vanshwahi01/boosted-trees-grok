"""Apply each experiment's decision rules and print the numbers reported in the paper.

    python analysis.py            every experiment with results in runs/
    python analysis.py e1 e4      selected experiments

The rules themselves are in grok/experiments.py. Unsolved runs count as the cap where rounds are compared.
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
from scipy import stats

RUNS = Path("runs")
RNG = np.random.default_rng(0)


def load(name):
    path = RUNS / f"{name}.jsonl"
    return [json.loads(line) for line in open(path)] if path.exists() else []


def by(rows, *keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) for k in keys) if len(keys) > 1 else r.get(keys[0])].append(r)
    return groups


def median_jump(rows, cap):
    """Median jump with unsolved runs counted as later than the cap; None when that median is censored."""
    mid = np.median([r["jump"] if r["jump"] else np.inf for r in rows])
    return None if np.isinf(mid) or mid > cap else float(mid)


def mean_sd(values, scale=100):
    values = scale * np.asarray(values, dtype=float)
    return f"{values.mean():.1f} ± {values.std():.1f}"


def boot_ci(values, stat=np.median, reps=4000):
    values = np.asarray(values)
    draws = [stat(RNG.choice(values, len(values))) for _ in range(reps)]
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def solved(rows):
    return sum(r["jump"] is not None for r in rows)


# ---------------------------------------------------------------- E1

def e1():
    rows = load("progress")
    if not rows:
        return
    main = [r for r in rows if r["arm"] == "progress"]
    shuffled = [r for r in rows if r["arm"] == "progress-shuffled"]
    jumps = np.array([r["jump"] for r in main if r["jump"]])
    print(f"E1a  solved {len(jumps)}/{len(main)} within 3000 rounds; median jump {np.median(jumps):.0f} "
          f"(IQR {np.percentile(jumps, 25):.0f}-{np.percentile(jumps, 75):.0f}); CV {jumps.std() / jumps.mean():.2f} "
          f"(95% CI {boot_ci(jumps, lambda v: v.std() / v.mean())[0]:.2f}-{boot_ci(jumps, lambda v: v.std() / v.mean())[1]:.2f})")
    grok = [r for r in main if r["jump"] and r["fit_round"] and r["jump"] - r["fit_round"] >= 50]
    print(f"     grokking rule met by {len(grok)}/{len(main)}; shuffled labels best test accuracy {max(max(r['test']) for r in shuffled):.3f}")

    above, mids = 0, []
    for r in main:
        if not (r["jump"] and r["fit_round"]) or r["jump"] - r["fit_round"] < 20:
            continue
        i = max((r["fit_round"] + r["jump"]) // 2 // 5 - 1, 0)
        null = np.percentile([s["align"][i] for s in shuffled], 99)
        above += r["align"][i] > null
        mids.append((r["align"][i], null, r["test"][i], r["dependence"][i]))
    mids = np.array(mids)
    share = above / len(mids)
    verdict = "visible build-up" if share >= 0.8 else "no visible build-up" if share <= 0.2 else "mixed"
    print(f"E1a  progress rule: {above}/{len(mids)} ({share:.0%}) above the shuffled 99th percentile at the plateau midpoint -> {verdict}")
    print(f"     at the midpoint: alignment median {np.median(mids[:, 0]):.3f} (shuffled 99th pct {np.median(mids[:, 1]):.3f}), "
          f"hidden-bit dependence {np.median(mids[:, 3]):.3f}, test accuracy {np.median(mids[:, 2]):.3f}")

    shares = [r for r in main if r["jump"] and r.get("len_plateau", 0) > 0 and r.get("top1_share") is not None]
    med = {key: float(np.median([r[key] for r in shares if r.get(key) is not None])) for key in
           ("top1_share", "top5_share", "early_share", "plateau_share", "before_jump_share", "remove_plateau", "remove_before_jump", "remove_single_min", "acc_at_jump")}
    verdict = ("one lucky tree" if med["top1_share"] >= 0.5 else
               "stored progress" if med["plateau_share"] >= 0.5 and med["top1_share"] <= 0.1 else "mixed")
    print(f"E1c  removal rule over {len(shares)} runs with plateau trees -> {verdict}")
    print(f"     median share of the parity coefficient at the jump: largest tree {med['top1_share']:.3f}, top five {med['top5_share']:.3f}, "
          f"early {med['early_share']:.3f}, plateau {med['plateau_share']:.3f}, last 50 rounds {med['before_jump_share']:.3f}")
    print(f"     test accuracy at the jump {med['acc_at_jump']:.3f}; without plateau trees {med['remove_plateau']:.3f}; "
          f"without the last 50 {med['remove_before_jump']:.3f}; without the most important single tree {med['remove_single_min']:.3f}")

    restart = load("restart")
    if not restart:
        return
    cap = 3000
    fresh = {r["seed"]: r["jump"] or cap for r in restart if r["arm"] == "fresh"}
    print("E1b  restart on fresh data, rounds to the jump after restarting (unsolved = 3000):")
    verdicts = {}
    for frac in (0.25, 0.5, 0.75, 0.9):
        warm = {r["seed"]: r["jump"] or cap for r in restart if r["arm"] == "warm" and r["frac"] == frac}
        base = {r["seed"]: r["jump"] or cap for r in restart if r["arm"] == "shuffled_warm" and r["frac"] == frac}
        seeds = sorted(set(warm) & set(fresh) & set(base))
        log_r = np.log([warm[s] / fresh[s] for s in seeds])
        lo, hi = boot_ci(log_r)
        p_fresh = stats.wilcoxon([warm[s] for s in seeds], [fresh[s] for s in seeds], alternative="less").pvalue
        p_base = stats.wilcoxon([warm[s] for s in seeds], [base[s] for s in seeds], alternative="less").pvalue
        verdicts[frac] = (lo, hi, p_base)
        print(f"     stop {frac:.0%}: warm/fresh median {np.exp(np.median(log_r)):.2f} (95% CI {np.exp(lo):.2f}-{np.exp(hi):.2f}); "
              f"shuffled-warm/fresh {np.exp(np.median(np.log([base[s] / fresh[s] for s in seeds]))):.2f}; "
              f"medians warm {np.median([warm[s] for s in seeds]):.0f}, shuffled-warm {np.median([base[s] for s in seeds]):.0f}, "
              f"fresh {np.median([fresh[s] for s in seeds]):.0f}; p(warm<fresh) {p_fresh:.2g}, p(warm<shuffled-warm) {p_base:.2g}")
    pairs = [(r["frac"], np.log((r["jump"] or cap) / fresh[r["seed"]])) for r in restart if r["arm"] == "warm" and r["seed"] in fresh]
    rho, p_rho = stats.spearmanr(*zip(*pairs))
    lo, hi, p_base = verdicts[0.5]
    build = hi < np.log(0.9) and p_base < 0.01 and rho < 0 and p_rho < 0.01
    luck = all(verdicts[f][0] > np.log(0.9) for f in (0.5, 0.75))
    print(f"     Spearman(stop fraction, log ratio) {rho:.3f}, p {p_rho:.2g} -> {'build-up' if build else 'luck' if luck else 'inconclusive'}")


# ---------------------------------------------------------------- E2

def fit_slope(groups, xs, cap):
    """Least-squares slope of log(median jump) on log(x) over groups, with a bootstrap over runs within groups."""
    def slope(samples):
        pts = [(np.log(x), np.log(m)) for x, rows in zip(xs, samples) if (m := median_jump(rows, cap))]
        return np.polyfit(*zip(*pts), 1)[0] if len(pts) >= 2 else np.nan
    est = slope(groups)
    draws = [slope([list(RNG.choice(rows, len(rows))) for rows in groups]) for _ in range(2000)]
    draws = [d for d in draws if np.isfinite(d)]
    return est, np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def e2():
    size = by(load("e2_size"), "k", "d")
    if size:
        print("E2a  hidden bits k by inputs d, n=10000: solved/20 and median jump")
        for k in sorted({k for k, _ in size}):
            cells = [(d, size[(k, d)]) for d in (15, 31, 63, 127) if (k, d) in size]
            print(f"     k={k}: " + "; ".join(f"d={d} {solved(rows)}/{len(rows)} {median_jump(rows, 10000) or 'censored'}" for d, rows in cells))
            if k in (3, 4):
                a, lo, hi = fit_slope([rows for _, rows in cells], [comb(d, k) for d, _ in cells], 10000)
                kind = [name for name, v in (("square-root search", 0.5), ("blind search", 1.0)) if lo <= v <= hi]
                print(f"          slope on log C(d,k): {a:.2f} (95% CI {lo:.2f}-{hi:.2f}) -> {', '.join(kind) or 'neither'}")
    data = by(load("e2_data"), "n")
    if data:
        print("E2b  training size, k=4 d=31: " + "; ".join(f"n={n} {solved(rows)}/{len(rows)} {median_jump(rows, 10000) or 'censored'}" for n, rows in sorted(data.items())))
    shape = by(load("e2_shape"), "arm")
    if shape:
        print("E2c  tree shape at the main setting: " + "; ".join(f"{arm} {solved(rows)}/{len(rows)} {median_jump(rows, 10000) or 'censored'}" for arm, rows in shape.items()))
        if "max_depth=3" in shape:
            print(f"     depth 3 solved {solved(shape['max_depth=3'])}/20 -> {'rule holds' if solved(shape['max_depth=3']) <= 1 else 'rule fails'}")
        lr = [(0.03, shape.get("learning_rate=0.03")), (0.1, shape.get("default")), (0.3, shape.get("learning_rate=0.3"))]
        if all(rows for _, rows in lr):
            b, lo, hi = fit_slope([rows for _, rows in lr], [x for x, _ in lr], 10000)
            print(f"     slope of log median jump on log learning rate: {b:.2f} (95% CI {lo:.2f}-{hi:.2f}) -> "
                  f"{'rounds scale with 1/learning rate' if lo <= -1 <= hi else 'not 1/learning rate'}")


# ---------------------------------------------------------------- E3

def e3():
    stop = by(load("e3_stop"), "arm")
    if stop:
        print("E3a  early stopping (runs that solve when trained for all rounds):")
        for arm, rows in stop.items():
            ok = [r for r in rows if r["full_jump"]]
            before = sum(r["stopped_before_jump"] for r in ok)
            print(f"     {arm}: {before}/{len(ok)} stopped before the jump; median stop round {np.median([r['stopped'] for r in rows]):.0f}; "
                  f"test accuracy early-stopped {mean_sd([r['final'] for r in rows])} vs all rounds {mean_sd([r['full_final'] for r in rows])}")
    tune = load("e3_tune")
    if tune:
        from grok.experiments import FLIPS, _tuned
        for f in FLIPS:
            print(f"E3b  tuned configuration at {f:.0%} flips: {_tuned(f)}")
    noise = by(load("e3_noise"), "flip", "arm")
    if noise:
        print("E3b  test accuracy (%) by label noise, 20 runs each:")
        for f in sorted({f for f, _ in noise}):
            print(f"     {f:.0%}: " + "; ".join(f"{arm} {mean_sd([r['final'] for r in rows])}" for (g, arm), rows in noise.items() if g == f))
        a, b = noise.get((0.1, "reweighted-forest")), noise.get((0.1, "boost-tuned"))
        if a and b:
            diff = 100 * (np.mean([r["final"] for r in a]) - np.mean([r["final"] for r in b]))
            p = stats.ttest_ind([r["final"] for r in a], [r["final"] for r in b], equal_var=False, alternative="greater").pvalue
            print(f"     at 10% flips the reweighted forest leads tuned boosting by {diff:.1f} points, p {p:.2g} -> "
                  f"{'advantage holds' if diff >= 5 and p < 0.01 else 'advantage does not hold'}")
    big = by(load("e3_big"), "d", "n", "arm")
    if big:
        print("E3c  k=3 with many inputs, test accuracy (%) over 5 runs:")
        for d, n in sorted({(d, n) for d, n, _ in big}):
            print(f"     d={d} n={n}: " + "; ".join(f"{arm} {mean_sd([r['final'] for r in rows])}" for (dd, nn, arm), rows in big.items() if (dd, nn) == (d, n)))
    long_net = by(load("e3_big_net"), "d", "n")
    if long_net:
        print("E3c  networks with 300000 steps: " + "; ".join(f"d={d} n={n} {solved(rows)}/{len(rows)} {mean_sd([r['final'] for r in rows])}"
                                                       for (d, n), rows in sorted(long_net.items())))
    net = by(load("e3_net"), "n", "arm")
    if net:
        print("E3d  networks at k=4: runs with the delay (train 99% at least 2000 steps before test 90%) / solved / runs")
        for (n, arm), rows in sorted(net.items()):
            delayed = 0
            for r in rows:
                fit = next((i for i, a in enumerate(r["train"]) if a >= 0.99), None)
                delayed += bool(r["jump"] and fit is not None and r["jump"] - 200 * (fit + 1) >= 2000)
            print(f"     n={n} {arm}: {delayed}/{solved(rows)}/{len(rows)}{'  <- shows the delay' if delayed >= 3 else ''}")


# ---------------------------------------------------------------- E4

def e4():
    tune = load("e4_tune")
    if tune:
        from grok.experiments import RW_GRID, _rw_config
        counts = by(tune, "depth", "colsample", "blend", "block")
        print(f"E4   tuned configuration {_rw_config()}; solved tuning runs (of 40) by configuration:")
        print("     " + "; ".join(f"{key}: {solved(rows)}" for key, rows in counts.items()))
    rows = by(load("e4"), "setting", "arm")
    if not rows:
        return
    print("E4   solved within 2000 rounds / runs, median jump, test accuracy (%):")
    for setting in dict.fromkeys(s for s, _ in rows):
        print(f"     {setting}: " + "; ".join(f"{arm} {solved(g)}/{len(g)} {median_jump(g, 2000) or '-'} {mean_sd([r['final'] for r in g])}"
                                          for (s, arm), g in rows.items() if s == setting))
    method, plain = "reweight-heldout", "plain"
    a = solved(rows[("k6", method)]) >= 15
    b = solved(rows[("flip10", method)]) >= 16
    m_main, p_main = rows[("main", method)], rows[("main", plain)]
    jm, jp = median_jump(m_main, 2000), median_jump(p_main, 2000)
    c = solved(m_main) >= solved(p_main) - 2 and jm is not None and jp is not None and jm <= 1.5 * jp
    print(f"     pass marks: (a) k=6 {solved(rows[('k6', method)])}/30 {'met' if a else 'not met'}; (b) 10% flips {solved(rows[('flip10', method)])}/20 "
          f"{'met' if b else 'not met'}; (c) main setting {solved(m_main)} vs {solved(p_main)} solved, median {jm} vs {jp} {'met' if c else 'not met'} "
          f"-> {'PASS' if (a or b) and c else 'FAIL'}")


# ---------------------------------------------------------------- E5

def e5():
    rows = by(load("e5"), "dataset", "arm")
    if not rows:
        return
    print("E5   test accuracy (%) over 10 splits:")
    for dataset in dict.fromkeys(d for d, _ in rows):
        print(f"     {dataset}: " + "; ".join(f"{arm} {mean_sd([r['final'] for r in g])}" for (d, arm), g in rows.items() if d == dataset))
        full = sorted(rows.get((dataset, "sklearn"), []), key=lambda r: r["seed"])
        early = sorted(rows.get((dataset, "sklearn-early"), []), key=lambda r: r["seed"])
        if full:
            late = sum((r["late_gain"] or 0) >= 0.10 for r in full)
            print(f"        delay: {late}/{len(full)} splits gain at least 10 points after training reaches 99% "
                  f"({'delayed learning' if late >= 5 else 'no delayed learning'}); median late gain {100 * np.median([r['late_gain'] or 0 for r in full]):.1f} points")
        if full and early and len(full) == len(early):
            cost = 100 * (np.mean([r["final"] for r in full]) - np.mean([r["final"] for r in early]))
            p = stats.ttest_rel([r["final"] for r in full], [r["final"] for r in early]).pvalue
            print(f"        early stopping costs {cost:.1f} points (p {p:.2g}) -> {'costly' if cost >= 2 and p < 0.01 else 'not costly'}; "
                  f"median stop round {np.median([r['stopped'] for r in early]):.0f}")
        if dataset in ("electricity", "MagicTelescope") and (dataset, "reweight-heldout") in rows:
            gap = 100 * (np.mean([r["final"] for r in rows[(dataset, "reweight-heldout")]]) - np.mean([r["final"] for r in rows[(dataset, "xgb-plain")]]))
            print(f"        reweighted boosting minus plain XGBoost: {gap:+.1f} points -> {'no harm' if abs(gap) <= 1 else 'harm' if gap < -1 else 'better'}")


def e5b():
    rows = by(load("e5b"), "source", "arm", "k")
    if not rows:
        return
    print("E5b  hidden XOR on median-cut real inputs vs uniform bits: solved, median jump, runs meeting the grokking rule, median leak")
    for key, g in sorted(rows.items()):
        grok = sum(1 for r in g if r["jump"] and r["fit_round"] and r["jump"] - r["fit_round"] >= 50)
        print(f"     {key[0]} {key[1]} k={key[2]}: {solved(g)}/{len(g)}, {median_jump(g, 3000)}, {grok}/{len(g)}, {np.median([r['low_order'] for r in g]):.3f}")
    for source in dict.fromkeys(k[0] for k in rows):
        real, uniform = rows.get((source, "real", 4), []), rows.get((source, "uniform", 4), [])
        count = lambda g: sum(1 for r in g if r["jump"] and r["fit_round"] and r["jump"] - r["fit_round"] >= 50)
        print(f"     {source} k=4: {count(real)} vs {count(uniform)} grokking runs -> "
              f"{'no delay on uniform bits either' if count(uniform) == 0 else 'delay kept' if count(real) >= count(uniform) / 2 else 'delay lost'}")


if __name__ == "__main__":
    chosen = sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5", "e5b"]
    for name in chosen:
        globals()[name]()
