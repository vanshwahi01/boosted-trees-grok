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


def _median_bits(name, data_home="data"):
    """Every feature of an OpenML dataset cut at its median into a 0/1 input; cached in data_home."""
    from pathlib import Path

    from sklearn.datasets import fetch_openml

    path = Path(data_home) / f"{name}_bits.npy"
    if path.exists():
        return np.load(path)
    x = np.asarray(fetch_openml(name, version=1, as_frame=False, parser="liac-arff", data_home=data_home).data, dtype=float)
    x = x[~np.isnan(x).any(1)]
    bits = (x > np.median(x, 0)).astype(np.float32)
    bits = bits[:, (bits.min(0) < bits.max(0))]
    tmp = path.with_suffix(f".{np.random.default_rng().integers(1 << 30)}.npy")
    np.save(tmp, bits)
    tmp.replace(path)
    return bits


def real_parity_data(name, k, n, seed):
    """Hidden XOR on real, correlated inputs: median-cut features of an OpenML dataset, rows sampled by the seed."""
    import zlib

    bits = _median_bits(name)
    rng = np.random.default_rng([zlib.crc32(name.encode()), k, n, seed])
    rel = rng.choice(bits.shape[1], k, replace=False)
    x = bits[rng.choice(len(bits), n + N_TEST, replace=False)]
    y = (x[:, rel].sum(1) % 2).astype(int)
    return x[:n], y[:n], x[n:], y[n:], rel
