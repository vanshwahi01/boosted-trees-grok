"""Hidden-XOR (sparse parity) data.

Each example has d random bits. The label is 1 when an odd number of k hidden bits are 1.
The hidden bits, the examples and any label noise are all fixed by (d, k, n, seed).
"""
import numpy as np

N_TEST = 4000


def parity_data(d, k, n, seed, flip=0.0, shuffle=False):
    """Training and test sets for one run, plus the indices of the hidden bits.

    flip     fraction of training labels flipped at random (test labels stay clean)
    shuffle  permute the training labels, which removes the rule entirely
    """
    rng = np.random.default_rng([d, k, n, seed])
    rel = rng.choice(d, k, replace=False)
    x = rng.integers(0, 2, (n + N_TEST, d)).astype(np.float32)
    y = (x[:, rel].sum(1) % 2).astype(int)
    xa, ya, xb, yb = x[:n], y[:n].copy(), x[n:], y[n:]
    if flip:
        ya = np.where(rng.random(n) < flip, 1 - ya, ya)
    if shuffle:
        ya = rng.permutation(ya)
    return xa, ya, xb, yb, rel


def fresh_sample(d, k, n, seed, draw=1):
    """A new training set for the same run: same hidden bits as parity_data(d, k, n, seed), new examples."""
    rel = np.random.default_rng([d, k, n, seed]).choice(d, k, replace=False)
    x = np.random.default_rng([d, k, n, seed, 1000 + draw]).integers(0, 2, (n, d)).astype(np.float32)
    return x, (x[:, rel].sum(1) % 2).astype(int)


DATASETS = ("monks-problems-1", "monks-problems-2", "monks-problems-3", "parity5_plus_5", "electricity", "MagicTelescope")


def openml_data(name, seed, data_home="data"):
    """A stratified 70/30 train/test split of an OpenML dataset, chosen by the seed. Downloads once into data_home."""
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split

    bunch = fetch_openml(name, version=1, as_frame=False, parser="liac-arff", data_home=data_home)
    x = np.asarray(bunch.data, dtype=np.float32)
    y = np.unique(bunch.target, return_inverse=True)[1]
    xa, xb, ya, yb = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)
    return xa, ya, xb, yb
