"""What we measure inside a trained model."""
import numpy as np


def first_above(curve, level):
    """1-based index of the first entry above level, or None."""
    return next((i + 1 for i, a in enumerate(curve) if a > level), None)


def tree_stats(nodes, rel):
    """Splits, splits on hidden bits, and leaves whose path asks about every hidden bit, for one tree."""
    relevant, splits, hits, complete = set(rel.tolist()), 0, 0, 0
    stack = [(0, frozenset())]
    while stack:
        i, seen = stack.pop()
        if nodes["is_leaf"][i]:
            complete += len(seen) == len(relevant)
            continue
        f = int(nodes["feature_idx"][i])
        splits += 1
        if f in relevant:
            hits += 1
            seen = seen | {f}
        stack += [(int(nodes["left"][i]), seen), (int(nodes["right"][i]), seen)]
    return splits, hits, complete


def tree_gain(nodes, rel):
    """Total split gain of one tree, and the part from splits on hidden bits."""
    split = nodes["is_leaf"] == 0
    gain, feature = nodes["gain"][split], nodes["feature_idx"][split]
    return float(gain.sum()), float(gain[np.isin(feature, rel)].sum())


def parity_sign(x, rel):
    """+1 where the hidden bits have odd parity (label 1), -1 otherwise."""
    return 2.0 * (x[:, rel].sum(1) % 2) - 1


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    scale = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / scale) if scale > 1e-12 else 0.0


def hidden_dependence(scores, x, rel):
    """Share of the variance of the model's scores explained by the hidden bits alone (any function of them)."""
    pattern = (x[:, rel] @ (2 ** np.arange(len(rel)))).astype(int)
    counts = np.bincount(pattern, minlength=2 ** len(rel))
    means = np.bincount(pattern, weights=scores, minlength=2 ** len(rel)) / np.maximum(counts, 1)
    total = scores.var()
    return float(means[pattern].var() / total) if total > 1e-12 else 0.0
