"""One function per model family. Each takes a settings dict ("cell") and returns a dict of results.

Every function draws its own data from the cell, so a run is fully reproducible from its cell.
"""
import json

import numpy as np
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from .data import fresh_sample, parity_data
from .measures import correlation, first_above, hidden_dependence, parity_sign, tree_gain, tree_stats

EVERY = 5  # rounds per stored point on the curves


def run_boost(cell, data=None):
    """scikit-learn histogram gradient boosting, with train/test accuracy and tree statistics per round."""
    xa, ya, xb, yb, rel = data or parity_data(cell["d"], cell["k"], cell["n"], cell["seed"], cell.get("flip", 0.0), cell.get("shuffle", False))
    model = HistGradientBoostingClassifier(
        max_iter=cell["rounds"], early_stopping=False, random_state=cell["seed"], **cell.get("params", {})
    ).fit(xa, ya)
    test = [float((p == yb).mean()) for p in model.staged_predict(xb)]
    train = [float((p == ya).mean()) for p in model.staged_predict(xa)]
    stats = np.array([tree_stats(t[0].nodes, rel) for t in model._predictors], dtype=float)
    bins = range(0, len(stats), EVERY)
    return dict(
        final=test[-1], final_train=train[-1], jump=first_above(test, 0.9), fit_round=first_above(train, 0.989),
        first_hit=first_above(stats[:, 2], 0.5),
        test=[round(test[min(i + EVERY, len(test)) - 1], 3) for i in bins],
        train=[round(train[min(i + EVERY, len(train)) - 1], 3) for i in bins],
        share=[round(stats[i:i + EVERY, 1].sum() / max(stats[i:i + EVERY, 0].sum(), 1), 3) for i in bins],
        complete=[int(stats[i:i + EVERY, 2].sum()) for i in bins],
    )


def run_other(cell):
    """Final accuracy of a single tree, random forest, AdaBoost, LightGBM or XGBoost."""
    xa, ya, xb, yb, _ = parity_data(cell["d"], cell["k"], cell["n"], cell["seed"], cell.get("flip", 0.0))
    seed = cell["seed"]
    if cell["model"] == "tree":
        model = DecisionTreeClassifier(random_state=seed)
    elif cell["model"] == "forest":
        model = RandomForestClassifier(500, n_jobs=1, random_state=seed)
    elif cell["model"] == "adaboost":
        model = AdaBoostClassifier(DecisionTreeClassifier(max_depth=5, random_state=seed), n_estimators=500, random_state=seed)
    elif cell["model"] == "lightgbm":
        import lightgbm
        model = lightgbm.LGBMClassifier(n_estimators=1000, num_leaves=31, learning_rate=0.1, verbose=-1, n_jobs=1, random_state=seed)
    else:
        import xgboost
        model = xgboost.XGBClassifier(n_estimators=1000, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=1, random_state=seed)
    model.fit(xa, ya)
    return dict(final=float((model.predict(xb) == yb).mean()), final_train=float((model.predict(xa) == ya).mean()))


def run_lib(cell):
    """Train and test curves for LightGBM or XGBoost at a fixed set of rounds."""
    xa, ya, xb, yb, _ = parity_data(cell["d"], cell["k"], cell["n"], cell["seed"])
    seed = cell["seed"]
    if cell["model"] == "lightgbm":
        import lightgbm
        model = lightgbm.LGBMClassifier(n_estimators=1000, num_leaves=31, learning_rate=0.1, verbose=-1, n_jobs=1, random_state=seed).fit(xa, ya)
        prob = lambda x, r: model.predict_proba(x, num_iteration=r)[:, 1]
    else:
        import xgboost
        model = xgboost.XGBClassifier(n_estimators=1000, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=1, random_state=seed).fit(xa, ya)
        prob = lambda x, r: model.predict_proba(x, iteration_range=(0, r))[:, 1]
    marks = [10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000]
    test = [float(((prob(xb, r) > 0.5) == yb).mean()) for r in marks]
    train = [float(((prob(xa, r) > 0.5) == ya).mean()) for r in marks]
    jump, fit = first_above(test, 0.9), first_above(train, 0.989)
    return dict(
        final=test[-1], final_train=train[-1], marks=marks, test=test, train=train,
        jump=jump and marks[jump - 1], fit_round=fit and marks[fit - 1],
    )


def run_reweight(cell, data=None):
    """Reweighted forest: a series of random forests, each sampling split inputs by the previous forest's importance.

    data  optional (x_train, y_train, x_test, y_test, hidden bits or None) instead of hidden-XOR data from the cell
    """
    import xgboost

    seed = cell["seed"]
    xa, ya, xb, yb, rel = data or parity_data(cell["d"], cell["k"], cell["n"], seed, cell.get("flip", 0.0), cell.get("shuffle", False))
    d = xa.shape[1]
    weights, test, train, share, top = np.ones(d), [], [], [], []
    for it in range(cell.get("iterations", 20)):
        model = xgboost.XGBRFClassifier(
            n_estimators=cell.get("trees", 200), max_depth=20, learning_rate=1.0, subsample=0.632,
            colsample_bynode=cell.get("mtry", max(int(np.sqrt(d)), 1)) / d, reg_lambda=0.0, min_child_weight=1.0,
            tree_method="hist", n_jobs=1, random_state=seed + it,
        )
        model.fit(xa, ya, feature_weights=weights)
        test.append(round(float((model.predict(xb) == yb).mean()), 4))
        train.append(round(float((model.predict(xa) == ya).mean()), 4))
        score = model.get_booster().get_score(importance_type="total_gain")
        weights = np.array([score.get(f"f{i}", 0.0) for i in range(d)]) + 1e-12
        weights = weights / weights.sum()
        if rel is not None:
            share.append(round(float(weights[rel].sum()), 4))
            top.append(int(set(np.argsort(weights)[-len(rel):].tolist()) == set(rel.tolist())))
        if len(test) >= 2 and min(test[-2:]) > 0.99:
            break
    return dict(
        final=test[-1], best=max(test), final_train=train[-1], jump=first_above(test, 0.9),
        test=test, train=train, share=share, top=top, iterations_run=len(test),
    )


def run_mlp(cell):
    """One-hidden-layer network (512 units) trained with SGD on a hinge loss, or AdamW on a logistic loss."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(cell["seed"])
    xa, ya, xb, yb, _ = parity_data(cell["d"], cell["k"], cell["n"], cell["seed"], cell.get("flip", 0.0))
    xa, xb = torch.tensor(2 * xa - 1), torch.tensor(2 * xb - 1)
    ya, yb = torch.tensor(2.0 * ya - 1), torch.tensor(2.0 * yb - 1)
    net = nn.Sequential(nn.Linear(cell["d"], 512), nn.ReLU(), nn.Linear(512, 1))
    wd = cell.get("wd", 0.01)
    if cell["optim"] == "sgd":
        opt = torch.optim.SGD(net.parameters(), lr=0.1, weight_decay=wd)
        loss_fn = lambda out, y: (1 - out * y).clamp(min=0).mean()
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        loss_fn = lambda out, y: nn.functional.soft_margin_loss(out, y)
    test, train, every = [], [], cell.get("eval_every", 200)
    for step in range(1, cell["steps"] + 1):
        idx = torch.randint(0, len(xa), (32,))
        loss = loss_fn(net(xa[idx]).squeeze(1), ya[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % every == 0:
            with torch.no_grad():
                test.append(round(float((net(xb).squeeze(1).sign() == yb).float().mean()), 3))
                train.append(round(float((net(xa).squeeze(1).sign() == ya).float().mean()), 3))
    jump = first_above(test, 0.9)
    return dict(final=test[-1], final_train=train[-1], jump=jump and jump * every, test=test, train=train)


def _binned(values, how="last"):
    """One value per EVERY rounds: the last value in each bin, or the bin mean."""
    values = np.asarray(values, dtype=float)
    bins = range(0, len(values), EVERY)
    if how == "last":
        return [round(float(values[min(i + EVERY, len(values)) - 1]), 4) for i in bins]
    return [round(float(values[i:i + EVERY].mean()), 4) for i in bins]


def run_progress(cell):
    """Boosting with progress measures every round, and tree-removal tests 100 rounds after the jump.

    Progress measures, all on the clean test set:
      align       correlation between the model's raw score and the hidden parity (+1/-1)
      dependence  share of the score's variance explained by the hidden bits alone
      tree_align  correlation between each new tree's contribution and the hidden parity
      gain_share  share of split gain from splits on hidden bits
    """
    xa, ya, xb, yb, rel = parity_data(cell["d"], cell["k"], cell["n"], cell["seed"], cell.get("flip", 0.0), cell.get("shuffle", False))
    model = HistGradientBoostingClassifier(max_iter=cell["rounds"], early_stopping=False, random_state=cell["seed"]).fit(xa, ya)
    test_scores = np.array(list(model.staged_decision_function(xb)), dtype=np.float32)
    train_scores = np.array(list(model.staged_decision_function(xa)), dtype=np.float32)
    test = ((test_scores > 0) == yb).mean(1)
    train = ((train_scores > 0) == ya).mean(1)
    chi = parity_sign(xb, rel)
    base = np.full((1, len(xb)), float(np.ravel(model._baseline_prediction)[0]), dtype=np.float32)
    contrib = np.diff(test_scores, axis=0, prepend=base)  # each tree's contribution to the test scores
    stats = np.array([tree_stats(t[0].nodes, rel) for t in model._predictors], dtype=float)
    gains = np.array([tree_gain(t[0].nodes, rel) for t in model._predictors])
    stored = range(EVERY - 1, len(test), EVERY)
    jump, fit = first_above(test, 0.9), first_above(train, 0.989)
    out = dict(
        final=float(test[-1]), final_train=float(train[-1]), jump=jump, fit_round=fit,
        test=_binned(test), train=_binned(train),
        share=[round(float(stats[i:i + EVERY, 1].sum() / max(stats[i:i + EVERY, 0].sum(), 1)), 4) for i in range(0, len(stats), EVERY)],
        gain_share=[round(float(gains[i:i + EVERY, 1].sum() / max(gains[i:i + EVERY, 0].sum(), 1e-12)), 4) for i in range(0, len(gains), EVERY)],
        complete=[int(stats[i:i + EVERY, 2].sum()) for i in range(0, len(stats), EVERY)],
        align=[round(correlation(test_scores[i], chi), 4) for i in stored],
        dependence=[round(hidden_dependence(test_scores[i], xb, rel), 4) for i in stored],
        tree_align=_binned([correlation(c, chi) for c in contrib], how="mean"),
    )
    if jump:
        # Where does the model's parity signal at the jump come from? The parity coefficient mean(score * parity)
        # adds up over trees, so each tree's share is exact. Accuracy after removing trees is recorded alongside.
        scores_at_jump, parts = test_scores[jump - 1], contrib[:jump]
        coef = (parts * chi).mean(1)
        total = float(coef.sum())
        accuracy = lambda scores: float(((scores > 0) == yb).mean())
        single = (((scores_at_jump[None, :] - parts) > 0) == yb).mean(1)
        blocks = dict(early=(0, min(fit or 0, jump)), plateau=(fit or 0, jump - 50), before_jump=(max(jump - 50, fit or 0, 0), jump))
        out.update(
            coef_at_jump=round(total, 5), top_tree_round=int(coef.argmax()) + 1,
            top1_share=round(float(coef.max()) / total, 4) if total > 0 else None,
            top5_share=round(float(np.sort(coef)[-5:].sum()) / total, 4) if total > 0 else None,
            acc_at_jump=accuracy(scores_at_jump), acc_at_fit=float(test[fit - 1]) if fit and fit <= jump else None,
            remove_single_min=float(single.min()),
            **{f"{name}_share": (round(float(coef[a:b].sum()) / total, 4) if b > a and total > 0 else None) for name, (a, b) in blocks.items()},
            **{f"remove_{name}": (accuracy(scores_at_jump - parts[a:b].sum(0)) if b > a else None) for name, (a, b) in blocks.items()},
            **{f"len_{name}": max(b - a, 0) for name, (a, b) in blocks.items()},
        )
    return out


def run_restart(cell):
    """Train `stop` rounds on the original data, then keep boosting on a fresh sample with the same hidden bits.

    arm  fresh          a new model on the fresh sample (stop = 0)
         warm           continue from the model trained on the original data
         shuffled_warm  continue from a model trained on the original inputs with shuffled labels
    Test accuracy is measured on the original clean test set; jump_after counts rounds after the restart.
    """
    xa, ya, xb, yb, _ = parity_data(cell["d"], cell["k"], cell["n"], cell["seed"], shuffle=cell["arm"] == "shuffled_warm")
    x2, y2 = fresh_sample(cell["d"], cell["k"], cell["n"], cell["seed"])
    stop = cell["stop"]
    model = HistGradientBoostingClassifier(max_iter=max(stop, 1), early_stopping=False, warm_start=True, random_state=cell["seed"])
    if stop:
        model.fit(xa, ya)
    model.set_params(max_iter=stop + cell["rounds"])
    model.fit(x2, y2)
    test = [float((p == yb).mean()) for p in model.staged_predict(xb)]
    train = [float((p == y2).mean()) for p in model.staged_predict(x2)]
    after = test[stop:]
    return dict(
        final=after[-1], at_restart=test[stop - 1] if stop else None,
        jump=first_above(after, 0.9), fit_after=first_above(train[stop:], 0.989), test=_binned(after),
    )


def run_until(cell):
    """Boosting in chunks of 100 rounds until 200 rounds after test accuracy first passes 90%, or until the cap.

    Gives the same model as one long fit; stopping early only saves time on settings that solve quickly.
    """
    xa, ya, xb, yb, _ = parity_data(cell["d"], cell["k"], cell["n"], cell["seed"], cell.get("flip", 0.0))
    cap, rounds, passed = cell.get("cap", 10000), 0, None
    model = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, warm_start=True, random_state=cell["seed"], **cell.get("params", {}))
    while rounds < cap and (passed is None or rounds < passed + 200):
        rounds = min(rounds + 100, cap)
        model.set_params(max_iter=rounds)
        model.fit(xa, ya)
        if passed is None and (model.predict(xb) == yb).mean() > 0.9:
            passed = rounds
    test = [float((p == yb).mean()) for p in model.staged_predict(xb)]
    train = [float((p == ya).mean()) for p in model.staged_predict(xa)]
    return dict(
        final=test[-1], final_train=train[-1], jump=first_above(test, 0.9), fit_round=first_above(train, 0.989),
        rounds_run=rounds, test=[round(a, 3) for a in test[24::25]], train=[round(a, 3) for a in train[24::25]],
    )


def _split(x, y, seed, fraction):
    """Hold out a fixed fraction of the training set, chosen by the seed."""
    order = np.random.default_rng([seed, 7]).permutation(len(x))
    cut = int(len(x) * fraction)
    return x[order[cut:]], y[order[cut:]], x[order[:cut]], y[order[:cut]]


def run_early(cell):
    """Early stopping on a 10% validation split, against the same model trained for all rounds on the same 90%."""
    xa, ya, xb, yb, _ = parity_data(cell["d"], cell["k"], cell["n"], cell["seed"])
    xt, yt, xv, yv = _split(xa, ya, cell["seed"], 0.1)
    seed, rounds, patience = cell["seed"], cell["rounds"], cell["patience"]
    accuracy = lambda pred: float((pred == yb).mean())
    if cell["lib"] == "sklearn":
        early = HistGradientBoostingClassifier(
            max_iter=rounds, early_stopping=True, n_iter_no_change=patience, scoring="loss", random_state=seed
        ).fit(xt, yt, X_val=xv, y_val=yv)
        stopped = int(early.n_iter_)
        full = HistGradientBoostingClassifier(max_iter=rounds, early_stopping=False, random_state=seed).fit(xt, yt)
        marks = list(range(1, rounds + 1))
        curve = [accuracy(p) for p in full.staged_predict(xb)]
    elif cell["lib"] == "xgboost":
        import xgboost
        params = dict(n_estimators=rounds, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=1, random_state=seed)
        early = xgboost.XGBClassifier(**params, early_stopping_rounds=patience).fit(xt, yt, eval_set=[(xv, yv)], verbose=False)
        stopped = int(early.best_iteration) + 1
        full = xgboost.XGBClassifier(**params).fit(xt, yt)
        marks = list(range(10, rounds + 1, 10))
        curve = [accuracy(full.predict_proba(xb, iteration_range=(0, r))[:, 1] > 0.5) for r in marks]
    else:
        import lightgbm
        params = dict(n_estimators=rounds, num_leaves=31, learning_rate=0.1, verbose=-1, n_jobs=1, random_state=seed)
        early = lightgbm.LGBMClassifier(**params).fit(
            xt, yt, eval_set=[(xv, yv)], callbacks=[lightgbm.early_stopping(patience, verbose=False)]
        )
        stopped = int(early.best_iteration_)
        full = lightgbm.LGBMClassifier(**params).fit(xt, yt)
        marks = list(range(10, rounds + 1, 10))
        curve = [accuracy(full.predict_proba(xb, num_iteration=r)[:, 1] > 0.5) for r in marks]
    jump = first_above(curve, 0.9)
    jump = jump and marks[jump - 1]
    return dict(
        final=accuracy(early.predict(xb)), stopped=stopped, full_final=curve[-1], full_jump=jump,
        stopped_before_jump=bool(jump and stopped < jump),
    )


def run_tune(cell):
    """Validation accuracy of one boosting configuration, on a 20% split of the (possibly noisy) training set."""
    xa, ya, xb, yb, _ = parity_data(cell["d"], cell["k"], cell["n"], cell["seed"], cell.get("flip", 0.0))
    xt, yt, xv, yv = _split(xa, ya, cell["seed"], 0.2)
    model = HistGradientBoostingClassifier(max_iter=cell["rounds"], early_stopping=False, random_state=cell["seed"], **cell["params"]).fit(xt, yt)
    return dict(final=float((model.predict(xb) == yb).mean()), val=float((model.predict(xv) == yv).mean()))


def run_mixed(cell):
    """Runs the model family named in cell["family"], for experiments that compare families."""
    families = dict(boost=run_boost, until=run_until, other=run_other, reweight=run_reweight, mlp=run_mlp, rwboost=run_rwboost)
    return families[cell["family"]](cell)


def _tree_walk(node, path, leaves, gains):
    """Collect each leaf's input path, and each split's (input, gain), from one tree of an XGBoost JSON dump."""
    if "leaf" in node:
        leaves[node["nodeid"]] = path
        return
    feature = int(node["split"][1:])
    gains.append((feature, node["gain"]))
    for child in node["children"]:
        _tree_walk(child, path + [feature], leaves, gains)


def run_rwboost(cell, data=None):
    """Reweighted boosting (E4): XGBoost trained in blocks, sampling split inputs by weights learned along the way.

    Before each block of rounds, every split chooses among a random subset of inputs (colsample of them), drawn with
    probability proportional to the weights. After the block, the weights move toward the inputs' new credit:
      score None       weights stay uniform (plain XGBoost when colsample is 1, random input subsets otherwise)
      score "train"    credit = split gain each input earned in the block, on the data it was fitted to
      score "heldout"  each block is fitted on 80% of the training set; every leaf of the new trees is credited with
                       how much it lowered the logistic loss on the other 20%, and that credit (if positive) goes
                       to every input on the leaf's path
    """
    import xgboost as xgb

    seed = cell["seed"]
    xa, ya, xb, yb, rel = data or parity_data(cell["d"], cell["k"], cell["n"], seed, cell.get("flip", 0.0))
    d = xa.shape[1]
    block, rounds, score = cell.get("block", 50), cell.get("rounds", 2000), cell.get("score")
    colsample, blend = cell.get("colsample", 1.0), cell.get("blend", 0.5)
    params = dict(
        objective="binary:logistic", max_depth=cell.get("depth", 6), eta=cell.get("lr", 0.1), tree_method="hist",
        colsample_bynode=colsample, base_score=0.5, nthread=1,
    )
    rng = np.random.default_rng([seed, 11])
    weights, booster = np.full(d, 1.0 / d), None
    dtest, test_margin, test, share = xgb.DMatrix(xb), np.zeros(len(xb)), [], []
    for start in range(0, rounds, block):
        new = min(block, rounds - start)
        if score == "heldout":
            order = rng.permutation(len(xa))
            val, fit = order[: len(xa) // 5], order[len(xa) // 5:]
        else:
            fit = np.arange(len(xa))
        dfit = xgb.DMatrix(xa[fit], label=ya[fit])
        dfit.set_info(feature_weights=weights)
        booster = xgb.train(dict(params, seed=seed * 1000 + start // block), dfit, num_boost_round=new, xgb_model=booster)
        for t in range(start, start + new):
            test_margin += booster.predict(dtest, output_margin=True, iteration_range=(t, t + 1))
            test.append(float(((test_margin > 0) == yb).mean()))
        if score:
            credit, trees = np.zeros(d), []
            for dump in booster[start:start + new].get_dump(dump_format="json", with_stats=True):
                leaves, gains = {}, []
                _tree_walk(json.loads(dump), [], leaves, gains)
                trees.append((leaves, gains))
            if score == "train":
                for leaves, gains in trees:
                    for feature, gain in gains:
                        credit[feature] += gain
            else:
                dval, yv = xgb.DMatrix(xa[val]), ya[val]
                margin = booster.predict(dval, output_margin=True, iteration_range=(0, start)) if start else np.zeros(len(val))
                leaf_of = booster[start:start + new].predict(dval, pred_leaf=True).astype(int).reshape(len(val), -1)
                sign = 2.0 * yv - 1
                for j, (leaves, _) in enumerate(trees):
                    part = booster.predict(dval, output_margin=True, iteration_range=(start + j, start + j + 1))
                    gain = np.logaddexp(0, -sign * margin) - np.logaddexp(0, -sign * (margin + part))
                    margin = margin + part
                    per_leaf = np.bincount(leaf_of[:, j], weights=gain)
                    for leaf, features in leaves.items():
                        if leaf < len(per_leaf) and per_leaf[leaf] > 0:
                            credit[features] += per_leaf[leaf]
            target = credit / credit.sum() if credit.sum() > 0 else np.full(d, 1.0 / d)
            weights = (1 - blend) * weights + blend * target
            weights = np.maximum(weights, 1e-4 / d)
            weights /= weights.sum()
        if rel is not None:
            share.append(round(float(weights[rel].sum()), 4))
    jump = first_above(test, 0.9)
    return dict(final=test[-1], best=max(test), jump=jump, test=_binned(test), share=share)


def run_real(cell):
    """One model on one train/test split of a real dataset (E5)."""
    from .data import openml_data

    xa, ya, xb, yb = openml_data(cell["dataset"], cell["seed"])
    seed, model = cell["seed"], cell["model"]
    accuracy = lambda pred: float((pred == yb).mean())
    if model == "sklearn":
        fitted = HistGradientBoostingClassifier(max_iter=cell["rounds"], early_stopping=False, random_state=seed).fit(xa, ya)
        test = [accuracy(p) for p in fitted.staged_predict(xb)]
        train = [float((p == ya).mean()) for p in fitted.staged_predict(xa)]
        fit = first_above(train, 0.989)
        return dict(
            final=test[-1], final_train=train[-1], fit_round=fit, at_fit=test[fit - 1] if fit else None,
            late_gain=(test[-1] - test[fit - 1]) if fit else None, best=max(test), best_round=int(np.argmax(test)) + 1,
            test=[round(a, 4) for a in test[4::5]], train=[round(a, 4) for a in train[4::5]],
        )
    if model == "sklearn-early":
        fitted = HistGradientBoostingClassifier(
            max_iter=cell["rounds"], early_stopping=True, n_iter_no_change=10, validation_fraction=0.1, scoring="loss", random_state=seed
        ).fit(xa, ya)
        return dict(final=accuracy(fitted.predict(xb)), stopped=int(fitted.n_iter_))
    if model == "forest":
        return dict(final=accuracy(RandomForestClassifier(500, n_jobs=1, random_state=seed).fit(xa, ya).predict(xb)))
    if model == "reweighted-forest":
        return run_reweight(cell, (xa, ya, xb, yb, None))
    return run_rwboost(cell, (xa, ya, xb, yb, None))


def run_real_xor(cell):
    """Boosting on a hidden XOR over median-cut real inputs (correlated bits), or over uniform bits as a control.

    low_order  the largest |correlation| between the label and the XOR of any proper subset of the hidden inputs;
               zero for uniform bits, positive when correlated inputs leak partial signal
    """
    from itertools import combinations

    from .data import real_parity_data

    if cell["dataset"] == "uniform":
        data = parity_data(cell["d"], cell["k"], cell["n"], cell["seed"])
    else:
        data = real_parity_data(cell["dataset"], cell["k"], cell["n"], cell["seed"])
    xa, ya, _, _, rel = data
    sign = 2.0 * ya - 1
    low = max(
        abs(float(np.mean(sign * (2.0 * (xa[:, list(sub)].sum(1) % 2) - 1))))
        for size in range(1, len(rel)) for sub in combinations(rel.tolist(), size)
    )
    out = run_boost(cell, data)
    out.update(low_order=round(low, 4), balance=round(float(ya.mean()), 4))
    return out
