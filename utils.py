import numpy as np
from typing import Tuple
from sklearn.datasets import load_iris  # allowed

RANDOM_STATE_DEFAULT = 42

def load_iris_data():
    iris = load_iris()
    X = iris.data.astype(float)
    y = iris.target.astype(int)
    feature_names = iris.feature_names
    target_names = iris.target_names
    return X, y, feature_names, target_names

def stratified_train_test_split(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.1, random_state: int = RANDOM_STATE_DEFAULT):
    rng = np.random.default_rng(random_state)
    classes = np.unique(y)
    train_idx, test_idx = [], []
    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_ratio)))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    train_idx = np.array(train_idx); test_idx = np.array(test_idx)
    rng.shuffle(train_idx); rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

def standardize_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sigma = X.std(axis=0, ddof=0)
    sigma[sigma == 0] = 1.0
    return mu, sigma

def standardize_transform(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (X - mu) / sigma

def train_val_split(X: np.ndarray, y: np.ndarray, val_ratio: float = 0.1, random_state: int = RANDOM_STATE_DEFAULT):
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    idx = np.arange(n); rng.shuffle(idx)
    n_val = max(1, int(n * val_ratio))
    val_idx = idx[:n_val]; tr_idx = idx[n_val:]
    return X[tr_idx], y[tr_idx], X[val_idx], y[val_idx]
